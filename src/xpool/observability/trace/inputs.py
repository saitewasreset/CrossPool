"""Confinement and explicit file inventory at the offline CLI boundary."""

from pathlib import Path

from xpool.observability.artifacts import ArtifactInputs, AttachmentIndex, read_artifacts
from xpool.observability.calibration_index import CalibrationIndex, build_calibration
from xpool.observability.reconstruction import Reconstruction, reconstruct
from xpool.observability.trace.models import TraceError, TraceErrorCode, TraceInputs


def confined(root: Path, name: str) -> Path:
    """Resolve a relative input or bundle member, rejecting directory escapes."""
    path = (root / name).resolve()
    if Path(name).is_absolute() or not path.is_relative_to(root.resolve()):
        raise TraceError(TraceErrorCode.INPUT, "path must remain relative to its input directory", path=path)
    return path


def load_inputs(root: Path, manifest: Path) -> tuple[Reconstruction, CalibrationIndex, tuple[str, ...]]:
    """Read an explicit JSON inventory and apply artifact and calibration verification.

    The manifest may live outside the raw directory. No discovery or raw writes
    occur. Structural errors raise TraceError; Artifact and calibration evidence errors retain
    their original structured ObservationError categories and sources.
    """
    try:
        declaration = TraceInputs.model_validate_json(manifest.read_bytes())
    except (OSError, ValueError) as error:
        raise TraceError(TraceErrorCode.INPUT, "invalid input manifest", path=manifest) from error
    chunks = tuple(confined(root, name) for name in declaration.chunks)
    metadata = tuple(confined(root, name) for name in declaration.metadata)
    quality = tuple(confined(root, name) for name in declaration.quality)
    attachment_root = confined(root, declaration.attachment_root) if declaration.attachment_root is not None else root
    indices = tuple(
        AttachmentIndex(entry.run_id, entry.owner, entry.entries, entry.closing_complete)
        for entry in declaration.attachment_indices
    )
    view = reconstruct(read_artifacts(ArtifactInputs(chunks, metadata, quality, indices, attachment_root)))
    index = build_calibration(view, declaration.samplers)
    paths = {manifest.resolve(), *chunks, *metadata, *quality}
    paths.update(attachment.path for attachment in view.attachments if attachment.path is not None)
    return view, index, tuple(str(path) for path in sorted(paths))


def prepare_output(output: Path, protected: tuple[Path, ...]) -> None:
    """Create a new output directory disjoint from every protected input tree.

    Existing directories are rejected. Failed publication may leave diagnostics
    or partial files, but the completion manifest is written only on success.
    """
    resolved = output.resolve()
    for path in protected:
        source = path.resolve()
        if resolved == source or resolved.is_relative_to(source) or source.is_relative_to(resolved):
            raise TraceError(TraceErrorCode.OUTPUT, "output overlaps input", path=output)
    try:
        output.mkdir(parents=True, exist_ok=False)
    except OSError as error:
        raise TraceError(TraceErrorCode.OUTPUT, "output must be a new separate directory", path=output) from error


def load_capture(path: Path) -> tuple[Reconstruction, CalibrationIndex, tuple[str, ...]]:
    """Load the immutable inventory and derive declarations from Writer facts."""
    from xpool.observability.calibration import CalibrationStatus, Sampler
    from xpool.observability.calibration_index import SamplerDeclaration, SamplerDiagnostics
    from xpool.observability.models import QualityCheckpoint
    from xpool.observability.trace.capture import CaptureManifest, FinalSource, RoutingIndex

    manifest = path / "manifest.json" if path.is_dir() else path
    root = manifest.parent
    paths = {manifest.resolve()}

    def members(names: tuple[str, ...]) -> tuple[Path, ...]:
        result = tuple(confined(root, name) for name in names)
        if len(set(result)) != len(result) or any(not file.is_file() for file in result):
            raise TraceError(TraceErrorCode.INPUT, "missing or duplicate Run artifact", path=manifest)
        paths.update(result)
        return result

    try:
        inventory = CaptureManifest.model_validate_json(manifest.read_bytes())
        run = str(inventory.run_id)
        chunks = members(inventory.chunks)
        metadata = members(inventory.metadata)
        quality = members(inventory.quality)
        members(inventory.graph_attachments)
        routing = tuple(
            RoutingIndex.model_validate_json(file.read_bytes()) for file in members(inventory.routing_indices)
        )
        receipts = tuple(FinalSource.model_validate_json(file.read_bytes()) for file in members(inventory.sources))
        if not receipts or len({item.producer_id for item in receipts}) != len(receipts):
            raise ValueError("missing or duplicate final Source records")
        if any(item.run_id != run for item in (*routing, *receipts)):
            raise ValueError("Run identity mismatch")
        artifacts = read_artifacts(
            ArtifactInputs(
                chunks,
                metadata,
                quality,
                tuple(
                    AttachmentIndex(item.run_id, item.producer_id, item.attachments, item.complete) for item in routing
                ),
                root,
            )
        )
        if any(item.run_id != run for item in artifacts.metadata):
            raise ValueError("metadata Run identity mismatch")

        clocks = {clock.id: clock for document in artifacts.metadata for clock in document.clock_domains}
        declarations = []
        for item in receipts:
            final = confined(root, f"quality.{item.producer_id}.{item.final_quality_revision}.json")
            if final not in quality:
                raise ValueError(f"missing final quality checkpoint: {final}")
            checkpoint = QualityCheckpoint.model_validate_json(final.read_bytes())
            if (
                (checkpoint.run_id, checkpoint.producer_id, checkpoint.revision)
                != (run, item.producer_id, item.final_quality_revision)
                or checkpoint.export_state == "active"
                or checkpoint.collection_state == "active"
            ):
                raise ValueError(f"invalid final quality checkpoint: {final}")
            if not item.device_clock:
                if item.rollback is not None:
                    raise ValueError("rollback requires a registered sampler")
                continue
            clock = clocks.get(item.device_clock)
            if clock is None or clock.raw_epoch is None:
                raise ValueError(f"missing sampler clock domain {item.device_clock}")
            sampler = Sampler(
                run_id=run,
                host_producer=item.producer_id,
                device_clock_domain_id=clock.id,
                raw_epoch=clock.raw_epoch,
            )
            if item.rollback is not None:
                attempt, previous, current = item.rollback
                if current >= previous:
                    raise ValueError("invalid clock rollback record")
                raise TraceError(
                    TraceErrorCode.CLOCK_ROLLBACK,
                    f"Run {run} Host Producer {sampler.host_producer} Device clock {clock.id} "
                    f"Epoch {sampler.raw_epoch} attempt {attempt}: {previous} -> {current}",
                    path=manifest,
                )
            counters = checkpoint.counters
            exact = checkpoint.has_final_totals
            declarations.append(
                SamplerDeclaration(
                    sampler=sampler,
                    declared_attempt_range=(1, counters.sample_attempted)
                    if exact and counters.sample_attempted
                    else None,
                    diagnostics=SamplerDiagnostics(
                        attempted=counters.sample_attempted if exact else None,
                        failed=counters.sample_failed if exact else None,
                        skipped_busy=counters.sample_skipped_busy if exact else None,
                    ),
                )
            )
    except TraceError:
        raise
    except (OSError, ValueError) as error:
        from xpool.observability.errors import ObservationError

        if isinstance(error, ObservationError):
            raise
        raise TraceError(TraceErrorCode.INPUT, f"invalid Run manifest or artifact: {error}", path=manifest) from error

    view = reconstruct(artifacts)
    index = build_calibration(view, declarations)
    for model in index.models:
        if CalibrationStatus.CLOCK_JUMP in model.reasons:
            raise TraceError(
                TraceErrorCode.CLOCK_ROLLBACK, f"clock rollback in {model.model_id.sampler}", path=manifest
            )
    paths.update(attachment.path for attachment in view.attachments if attachment.path is not None)
    return view, index, tuple(str(member) for member in sorted(paths))
