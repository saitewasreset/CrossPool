"""Final Source records and the portable inventory of a closed Run."""

from pathlib import Path
from typing import Literal
from uuid import UUID

from xpool.observability.models import ContractVersion, RoutingAttachment, StrictModel, positive_uint64, uint64


class FinalSource(StrictModel):
    contract_version: ContractVersion
    run_id: str
    producer_id: positive_uint64
    chunks: uint64
    metadata: uint64
    quality: positive_uint64
    final_quality_revision: positive_uint64
    device_clock: uint64
    rollback: tuple[positive_uint64, uint64, uint64] | None


class RoutingIndex(StrictModel):
    contract_version: ContractVersion
    run_id: str
    producer_id: positive_uint64
    complete: bool
    attachments: tuple[RoutingAttachment, ...]


class CaptureManifest(StrictModel):
    version: Literal[1] = 1
    run_id: UUID
    sources: tuple[str, ...]
    chunks: tuple[str, ...]
    metadata: tuple[str, ...]
    quality: tuple[str, ...]
    routing_indices: tuple[str, ...]
    graph_attachments: tuple[str, ...]


def publish_capture(root: Path, run_id: UUID, producers: set[int], byte_limit: int) -> None:
    """Inventory completed Writer publications after all expected processes exit."""
    from os import link
    from tempfile import NamedTemporaryFile

    def names(pattern: str) -> tuple[str, ...]:
        return tuple(sorted(str(path.relative_to(root)) for path in root.glob(pattern) if path.is_file()))

    sources = tuple(f"final.{producer}.json" for producer in sorted(producers))
    chunks: list[str] = []
    metadata: list[str] = []
    quality: list[str] = []
    routing: list[str] = []
    for producer, source in zip(sorted(producers), sources, strict=True):
        receipt = FinalSource.model_validate_json((root / source).read_bytes())
        if receipt.run_id != str(run_id) or receipt.producer_id != producer:
            raise ValueError(f"final Source identity mismatch: {root / source}")
        source_chunks = names(f"chunks/{producer}/*.xpool")
        source_metadata = names(f"metadata.{producer}.*.json")
        source_quality = names(f"quality.{producer}.*.json")
        final_quality = f"quality.{producer}.{receipt.final_quality_revision}.json"
        if (
            len(source_chunks) != receipt.chunks
            or len(source_metadata) != receipt.metadata
            or len(source_quality) != receipt.quality
            or final_quality not in source_quality
        ):
            raise ValueError(f"published files disagree with final Source record: {root / source}")
        chunks.extend(source_chunks)
        metadata.extend(source_metadata)
        quality.extend(source_quality)
        routing.extend(names(f"attachments.{producer}.json"))

    inventory = CaptureManifest(
        run_id=run_id,
        sources=sources,
        chunks=tuple(chunks),
        metadata=tuple(metadata),
        quality=tuple(quality),
        routing_indices=tuple(routing),
        graph_attachments=names("graph/*.json"),
    )
    data = inventory.model_dump_json().encode()
    if len(data) > byte_limit:
        raise ValueError(f"Run manifest exceeds the metadata byte limit: {root}")
    with NamedTemporaryFile(dir=root, prefix=".manifest.") as temporary:
        temporary.write(data)
        temporary.flush()
        link(temporary.name, root / "manifest.json")
