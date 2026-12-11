from __future__ import annotations

from pathlib import Path
from typing import Literal
from uuid import UUID

import safetensors
import torch
from pydantic import BaseModel, ConfigDict, TypeAdapter

import xpool.native
from xpool.config import DebugConfig, FabricObserverDebugConfig, FfnRoutingObserverDebugConfig, GraphObserverDebugConfig
from xpool.native import RuntimeRole
from xtest.harness.native.fabric.protocol import (
    DeliveryVariant,
    FabricAtnAgentTrace,
    FabricCoordinatorTrace,
    FabricFailureEvidence,
    FabricFfnAgentTrace,
    FabricGraphStructureEvidence,
    FabricParticipantReport,
    FabricRoutingEvidence,
    FabricRoutingRecordEvidence,
    FabricTrace,
)
from xtest.harness.support.native.observer import read_fabric_observations
from xtest.harness.support.native.timeline import read_sources


def fabric_debug_options(
    *,
    graph_observer: bool = False,
    routing_observer: bool = False,
) -> xpool.native.debug.Options:
    """Return native debug options for traced Fabric execution."""

    outdir = Path.cwd()
    return DebugConfig(
        fabric_observer=FabricObserverDebugConfig(enable=True, outdir=outdir),
        graph_observer=GraphObserverDebugConfig(enable=graph_observer, outdir=outdir if graph_observer else None),
        ffn_routing_observer=FfnRoutingObserverDebugConfig(
            enable=routing_observer, outdir=outdir if routing_observer else None
        ),
    ).native_options()


class GraphStructureEvidence(BaseModel):
    model_config = ConfigDict(extra="ignore")
    kind: Literal["primary", "lane_service"]
    index: int
    binding_site_count: int
    compute_branch_count: int
    delivery_branch_count: int


ROUTING_PUBLISHED = 550
ROUTING_ATTACHMENT_RESERVED = 1


class RoutingRecordEvidence(BaseModel):
    model_config = ConfigDict(extra="ignore")
    owner: int
    sequence: int
    status: Literal["published"]
    generation: int
    instance_index: int
    invocation_sequence: int
    layer_ordinal: int
    lane_index: int
    lease_sequence: int
    publisher: int
    pe: int
    clock_domain_id: int
    raw_publication_time_ns: int
    shape: list[int]


class RoutingIndexEntry(RoutingRecordEvidence):
    path: str
    tensor_keys: tuple[str, str]


class RoutingIndex(BaseModel):
    run_id: UUID
    contract_version: Literal[8]
    producer_id: int
    complete: Literal[True]
    attachments: list[RoutingIndexEntry]


def fabric_trace_report(
    role: RuntimeRole,
    pe: int,
    outdir: Path,
    failure: xpool.native.fabric.FailurePayload | None,
    *,
    routing_expected: bool,
) -> FabricParticipantReport:
    """Read published timeline artifacts after worker retirement, retaining test facts."""

    sources = read_sources(outdir)
    device = next(
        source
        for source in sources
        if any(p.id == source.metadata.producer_id and p.source == "device" for p in source.metadata.producers)
    )
    assert device.quality is not None
    counters = device.quality.counters
    records: list[FabricTrace] = []
    for source in read_fabric_observations(outdir):
        if source["pe"] != pe:
            continue
        for record in source["records"]:
            common = {
                "instance_index": record["instance_index"],
                "invocation_sequence": record["invocation_sequence"],
                "layer_ordinal": record["layer_ordinal"],
                "payload_rows": record["payload_rows"],
                "executor_lane_index": record["facts"]["executor_lane_index"],
                "executor_lease_sequence": record["facts"]["executor_lease_sequence"],
            }
            events = record["events_ns"]
            if record["kind"] == "atnagent":
                records.append(
                    FabricAtnAgentTrace(
                        **common,
                        forward_mode={
                            "prefill": xpool.native.ffn.ForwardMode.PREFILL,
                            "decode": xpool.native.ffn.ForwardMode.DECODE,
                            "idle": xpool.native.ffn.ForwardMode.IDLE,
                        }[record["facts"]["forward_mode"]],
                        submission_prepared_ns=events.get("submission_prepared", 0),
                        output_acknowledgement_published_ns=events.get("output_acknowledgement_published", 0),
                    )
                )
            elif record["kind"] == "coordinator":
                scheduler = record["facts"]["scheduler"]
                records.append(
                    FabricCoordinatorTrace(
                        **common,
                        ready_ticket=scheduler["ready_ticket"] if scheduler["policy"] == "fifo" else None,
                        enqueued_ns=events.get("enqueued", 0),
                        scheduled_ns=events.get("scheduled", 0),
                        lane_released_ns=events.get("lane_released", 0),
                    )
                )
            else:
                records.append(
                    FabricFfnAgentTrace(
                        **common,
                        payload_row_capacity=record["facts"]["payload_row_capacity"],
                        delivery={
                            "direct_partial": DeliveryVariant.DIRECT_PARTIAL,
                            "single_complete": DeliveryVariant.SINGLE_COMPLETE,
                            "replicated_complete": DeliveryVariant.REPLICATED_COMPLETE,
                        }[record["facts"]["delivery"]],
                        lane_execution_observed_ns=events.get("lane_execution_observed", 0),
                        compute_started_ns=events.get("compute_started", 0),
                        compute_completed_ns=events.get("compute_completed", 0),
                        completion_published_ns=events.get("completion_published", 0),
                    )
                )
    structures = [
        GraphStructureEvidence.model_validate_json(path.read_bytes()) for path in sorted(outdir.rglob("graph/*.json"))
    ]
    primary = sorted((s for s in structures if s.kind == "primary"), key=lambda s: s.index)
    lanes = sorted((s for s in structures if s.kind == "lane_service"), key=lambda s: s.index)
    routing_records: list[FabricRoutingRecordEvidence] = []
    if not routing_expected:
        assert all(event.kind != ROUTING_PUBLISHED for source in sources for event in source.events)
        assert counters.attachment_attempted == 0

    routing_events = {
        (event.attachment_owner, event.attachment_sequence): event
        for source in sources
        for event in source.events
        if event.kind == ROUTING_PUBLISHED and event.data0 == ROUTING_ATTACHMENT_RESERVED
    }
    for path in sorted(outdir.rglob("routing/*.safetensors")):
        with safetensors.safe_open(path, framework="pt", device="cpu") as data:
            metadata = data.metadata()
            assert metadata is not None and metadata["contract_version"] == "8"
            attachments = TypeAdapter(list[RoutingRecordEvidence]).validate_json(metadata["records"])
            producer = int(metadata["producer_id"])
            root = path.parent.parent
            closing = RoutingIndex.model_validate_json((root / f"attachments.{producer}.json").read_bytes())
            assert closing.producer_id == producer
            assert closing.run_id == device.metadata.run_id == UUID(metadata["run_id"])
            by_identity = {(entry.owner, entry.sequence): entry for entry in closing.attachments}
            assert len(by_identity) == len(closing.attachments) == len(attachments)

            # Compare real publication facts before reading the tensors by location.
            for index, record in enumerate(attachments):
                identity = (record.owner, record.sequence)
                entry = by_identity.pop(identity)
                assert record.model_dump() == entry.model_dump(exclude={"path", "tensor_keys"})
                assert entry.path == path.relative_to(root).as_posix()
                assert entry.tensor_keys == (f"records.{index}.topk_ids", f"records.{index}.topk_weights")
                assert record.owner == record.publisher == producer
                event = routing_events.pop(identity)
                assert record.model_dump(
                    exclude={"owner", "sequence", "status", "publisher", "raw_publication_time_ns", "shape"}
                ) == event.model_dump(
                    include={
                        "generation",
                        "instance_index",
                        "invocation_sequence",
                        "layer_ordinal",
                        "lane_index",
                        "lease_sequence",
                        "pe",
                        "clock_domain_id",
                    }
                )
                assert record.raw_publication_time_ns == event.raw_time_ns
                assert record.shape == [event.payload_rows, event.data1]
                ids = data.get_tensor(entry.tensor_keys[0])
                weights = data.get_tensor(entry.tensor_keys[1])
                assert list(ids.shape) == list(weights.shape) == record.shape
                routing_records.append(
                    FabricRoutingRecordEvidence(
                        record.instance_index,
                        record.invocation_sequence,
                        record.layer_ordinal,
                        ids.shape[0],
                        ids.shape[1],
                        bytes(ids.view(torch.uint8).flatten().tolist()),
                        bytes(weights.view(torch.uint8).flatten().tolist()),
                    )
                )
    # Complete qualification runs require a payload for every reserved event.
    assert not routing_events
    return FabricParticipantReport(
        role=role,
        pe=pe,
        sequence=counters.attempted,
        dropped=counters.dropped_full + counters.post_commit_lost,
        records=tuple(records),
        failure=None
        if failure is None
        else FabricFailureEvidence(
            failure.result_code,
            failure.origin_pe,
            failure.key.instance_index,
            failure.key.invocation_sequence,
            failure.layer_ordinal,
        ),
        graph_structure=FabricGraphStructureEvidence(
            tuple(s.binding_site_count for s in primary),
            tuple(s.compute_branch_count for s in lanes),
            tuple(s.delivery_branch_count for s in lanes),
        )
        if role is RuntimeRole.FFNAGENT
        else None,
        routing=FabricRoutingEvidence(
            counters.attachment_attempted,
            counters.attachment_capacity_exhausted
            + counters.attachment_payload_oversize
            + counters.attachment_not_collected
            + counters.attachment_publish_failed,
            tuple(routing_records),
        )
        if routing_expected
        else None,
    )
