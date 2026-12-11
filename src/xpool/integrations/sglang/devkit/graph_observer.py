"""Observe actual SGLang graph backend and eager Host calls."""

from __future__ import annotations

import atexit
import functools
import logging
import time
from collections.abc import Callable
from contextvars import ContextVar
from enum import IntEnum
from threading import RLock
from weakref import WeakKeyDictionary

import torch
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.runner.eager_runner import EagerRunner
from sglang.srt.model_executor.runner.shape_key import ShapeKey
from sglang.srt.model_executor.runner_backend.breakable_cuda_graph_backend import BreakableCudaGraphBackend
from sglang.srt.model_executor.runner_backend.cuda_graph_dedup_mixin import (
    DedupedCudaGraph,
    DedupedCudaGraphRegistry,
    dedup_update,
)
from sglang.srt.model_executor.runner_backend.full_cuda_graph_backend import FullCudaGraphBackend

import xpool.native.devkit.graph_observer
from xpool.native import RuntimeRole

__all__ = ["close", "install"]
runtime_roles = frozenset({RuntimeRole.INSTANCE})
logger = logging.getLogger(__name__)
installed = False
enqueue_failures = 0
first_failure = ""

type GraphBackend = FullCudaGraphBackend | BreakableCudaGraphBackend
type GraphCaller = GraphBackend | EagerRunner


class Boundary(IntEnum):
    """Host Graph boundary kinds in the timeline contract."""

    CAPTURE_BEGIN = 500
    CAPTURE_END = 501
    CAPTURE_ERROR = 502
    TEMPLATE_INSTALLED = 503
    CALL_BEGIN = 504
    CALL_END = 505
    CALL_ERROR = 506
    TEMPLATE_RETIRED = 509


class Phase(IntEnum):
    """Forward phase carried by SGLang Graph events."""

    DECODE = 1
    PREFILL = 2


class Mode(IntEnum):
    """SGLang execution mode in the timeline contract."""

    REPLAY = 1
    EAGER = 2


templates: WeakKeyDictionary[GraphBackend, dict[ShapeKey, int]] = WeakKeyDictionary()
nested_eager = ContextVar("xpool_nested_eager", default=False)
retaining_graphs = ContextVar("xpool_retaining_graphs", default=False)
replay_lock = RLock()
retained_graphs: WeakKeyDictionary[torch.cuda.CUDAGraph, bool] = WeakKeyDictionary()


def install() -> None:
    """Wrap the selected backend's actual capture and replay calls."""

    global installed
    if installed:
        return

    for backend, phase in ((FullCudaGraphBackend, Phase.DECODE), (BreakableCudaGraphBackend, Phase.PREFILL)):
        setattr(backend, "capture_one", wrap_capture(phase, backend.capture_one))
        setattr(backend, "replay", wrap_replay(phase, backend.replay))
        setattr(backend, "cleanup", wrap_cleanup(phase, backend.cleanup))
    setattr(EagerRunner, "execute", wrap_eager(EagerRunner.execute))
    graph = torch.cuda.CUDAGraph
    setattr(graph, "__new__", staticmethod(wrap_graph_new(graph.__new__)))
    setattr(graph, "capture_end", wrap_graph_capture_end(graph.capture_end))
    setattr(graph, "replay", wrap_graph_launch(graph.replay))
    setattr(DedupedCudaGraphRegistry, "replay", wrap_dedup_launch(DedupedCudaGraphRegistry.replay))
    atexit.register(close)
    installed = True


def record_event(
    caller: GraphCaller,
    phase: Phase,
    boundary: Boundary,
    identity: int = 0,
    template: int = 0,
    mode: Mode = Mode.REPLAY,
) -> int:
    """Preserve serving behavior and account for pre-enqueue failures."""

    try:
        return xpool.native.devkit.graph_observer.record_host(
            boundary, phase, type(caller).__name__, identity, template, time.monotonic_ns(), mode
        )
    except Exception as error:
        record_failure(error)
        return 0


def record_failure(error: Exception) -> None:
    """Retain one bounded diagnostic for reporting outside the execution path."""

    global enqueue_failures, first_failure
    enqueue_failures = min(enqueue_failures + 1, 2**64 - 1)
    if not first_failure:
        first_failure = f"{type(error).__name__}: {error}"[:512]


def wrap_graph_new(original: Callable[..., torch.cuda.CUDAGraph]) -> Callable[..., torch.cuda.CUDAGraph]:
    """Keep raw node handles for the observed default capture path."""

    def wrapped(cls: type[torch.cuda.CUDAGraph], keep_graph: bool = False) -> torch.cuda.CUDAGraph:
        if keep_graph or not retaining_graphs.get():
            return original(cls, keep_graph)
        graph = original(cls, True)
        retained_graphs[graph] = True
        return graph

    return wrapped


def wrap_graph_capture_end[R](original: Callable[[torch.cuda.CUDAGraph], R]) -> Callable[[torch.cuda.CUDAGraph], R]:
    """Keep the original eager instantiation point for retained captures."""

    @functools.wraps(original)
    def wrapped(graph: torch.cuda.CUDAGraph) -> R:
        result = original(graph)
        if graph in retained_graphs:
            graph.instantiate()
        return result

    return wrapped


def wrap_graph_launch[R](original: Callable[[torch.cuda.CUDAGraph], R]) -> Callable[[torch.cuda.CUDAGraph], R]:
    """Apply parameters to one physical GraphExec launch."""

    @functools.wraps(original)
    def wrapped(graph: torch.cuda.CUDAGraph) -> R:
        if graph not in retained_graphs:
            return original(graph)

        # GraphExec mutation and the original launch must have one Host owner.
        with replay_lock:
            device = xpool.native.devkit.graph_observer
            bound = False
            try:
                raw = graph.raw_cuda_graph()
                executable = graph.raw_cuda_graph_exec()
                stream = torch.cuda.current_stream().cuda_stream
                bound = device.bind_replay(raw, executable, stream, True)
            except Exception as error:
                record_failure(error)
            try:
                return original(graph)
            finally:
                if bound:
                    try:
                        device.bind_replay(raw, executable, stream, False)
                    except Exception as error:
                        record_failure(error)

    return wrapped


def wrap_dedup_launch(
    original: Callable[[DedupedCudaGraphRegistry, DedupedCudaGraph, int], None],
) -> Callable[[DedupedCudaGraphRegistry, DedupedCudaGraph, int], None]:
    """Update the shared executable from the selected raw Graph before launch."""

    @functools.wraps(original)
    def wrapped(registry: DedupedCudaGraphRegistry, graph: DedupedCudaGraph, stream: int) -> None:
        group = graph.group
        if group is None:
            return original(registry, graph, stream)

        with replay_lock:
            device = xpool.native.devkit.graph_observer
            raw = graph.raw_graph
            restore = True
            try:
                restore = device.bind_replay(raw, 0, stream, True)
                if restore:
                    # The registry owns topology matching and the real launch.
                    # A whole-Graph update takes nodes from the selected capture.
                    updated, detail = dedup_update(group.graph_exec, raw)
                    if not updated:
                        raise RuntimeError(f"Graph Context update failed ({detail})")
                    group.current_raw_graph = raw
            except Exception as error:
                record_failure(error)
                if restore:
                    # Restore before the registry attempts its production update.
                    clear_dedup_context(graph, stream)
                    restore = False

            try:
                original(registry, graph, stream)
            finally:
                if restore:
                    clear_dedup_context(graph, stream)

    return wrapped


def clear_dedup_context(graph: DedupedCudaGraph, stream: int) -> None:
    """Force a new whole-Graph update after restoring capture parameters."""

    try:
        xpool.native.devkit.graph_observer.bind_replay(graph.raw_graph, 0, stream, False)
    except Exception as error:
        record_failure(error)
    finally:
        if graph.group is not None:
            graph.group.current_raw_graph = 0


def wrap_capture[R](phase: Phase, original: Callable[..., R]) -> Callable[..., R]:
    """Track one actual captured shape, including recapture of that shape."""

    @functools.wraps(original)
    def wrapped(backend: GraphBackend, shape_key: ShapeKey, *args: object, **kwargs: object) -> R:
        identity = record_event(backend, phase, Boundary.CAPTURE_BEGIN)
        scope = nested_eager.set(True)
        retention = retaining_graphs.set(identity != 0)
        try:
            result = original(backend, shape_key, *args, **kwargs)
        except BaseException:
            if identity:
                record_event(backend, phase, Boundary.CAPTURE_ERROR, identity)
            raise
        finally:
            retaining_graphs.reset(retention)
            nested_eager.reset(scope)

        # Successful capture replaces the backend's Graph for this shape.
        registered = templates.setdefault(backend, {})
        previous = registered.pop(shape_key, 0)
        if previous:
            record_event(backend, phase, Boundary.TEMPLATE_RETIRED, previous)
        if identity:
            registered[shape_key] = identity
            record_event(backend, phase, Boundary.CAPTURE_END, identity)
            record_event(backend, phase, Boundary.TEMPLATE_INSTALLED, identity)
        return result

    return wrapped


def wrap_call[R](caller: GraphCaller, phase: Phase, mode: Mode, template: int, original: Callable[[], R]) -> R:
    """Measure a Host call around the actual execution entry."""

    identity = record_event(caller, phase, Boundary.CALL_BEGIN, template=template, mode=mode)
    device = xpool.native.devkit.graph_observer
    observing = False
    if identity:
        try:
            observing = device.begin_device(identity, template, phase, mode)
        except Exception as error:
            record_failure(error)

    try:
        result = original()
    except BaseException:
        if identity:
            record_event(caller, phase, Boundary.CALL_ERROR, identity, template, mode)
        raise
    else:
        if identity:
            record_event(caller, phase, Boundary.CALL_END, identity, template, mode)
        return result
    finally:
        # The Device boundary is ordered on the original execution Stream.
        if observing:
            try:
                device.end_device(identity)
            except Exception as error:
                record_failure(error)


def wrap_replay[R](phase: Phase, original: Callable[..., R]) -> Callable[..., R]:
    """Use one identity for the complete backend replay, including break callbacks."""

    @functools.wraps(original)
    def wrapped(backend: GraphBackend, shape_key: ShapeKey, *args: object, **kwargs: object) -> R:
        registered = templates.get(backend)
        template = registered.get(shape_key, 0) if registered else 0
        # Eager break callbacks are part of this Replay, alongside its CUDA segments.
        scope = nested_eager.set(True)
        try:
            return wrap_call(
                backend, phase, Mode.REPLAY, template, lambda: original(backend, shape_key, *args, **kwargs)
            )
        finally:
            nested_eager.reset(scope)

    return wrapped


def wrap_eager[R](original: Callable[..., R]) -> Callable[..., R]:
    """Observe standalone eager dispatch; warmup belongs to construction."""

    @functools.wraps(original)
    def wrapped(runner: EagerRunner, forward_batch: ForwardBatch, *args: object, **kwargs: object) -> R:
        if nested_eager.get():
            return original(runner, forward_batch, *args, **kwargs)
        mode = forward_batch.forward_mode
        phase = Phase.DECODE if mode.is_decode() or mode.is_idle() else Phase.PREFILL
        return wrap_call(runner, phase, Mode.EAGER, 0, lambda: original(runner, forward_batch, *args, **kwargs))

    return wrapped


def wrap_cleanup[R](phase: Phase, original: Callable[..., R]) -> Callable[..., R]:
    """Retire template registrations at the owning backend's cleanup."""

    @functools.wraps(original)
    def wrapped(backend: GraphBackend, *args: object, **kwargs: object) -> R:
        result = original(backend, *args, **kwargs)
        for identity in templates.pop(backend, {}).values():
            record_event(backend, phase, Boundary.TEMPLATE_RETIRED, identity)
        return result

    return wrapped


def close() -> bool:
    """Report retained diagnostics at process retirement."""

    if enqueue_failures:
        logger.warning("Graph event submission failures=%s first_failure=%s", enqueue_failures, first_failure)
    return enqueue_failures == 0
