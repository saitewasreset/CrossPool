from __future__ import annotations

import json
import struct
from pathlib import Path
from uuid import UUID

import pytest

from xtest.harness.support.native.observer import assert_transport_observations
from xtest.harness.support.native.timeline import read_sources


def write_vector(tmp_path: Path) -> Path:
    """Write one Transport boundary and matching source metadata."""

    run_id = UUID("11111111-1111-4111-8111-111111111111")
    metadata = json.dumps(
        {
            "contract_version": 8,
            "run_id": str(run_id),
            "producer_id": 3,
            "revision": 1,
            "clock_domain_id": 2,
            "process": {"pid": 101, "runtime_role": "instance"},
            "producers": [{"id": 3, "source": "device"}],
            "generations": [],
            "graph_templates": [],
        }
    ).encode()
    payload = bytearray(256)
    struct.pack_into("<QQQIIQQQQ", payload, 0, 1, 100, 2, 100, 7, 1, 2, 1, 1)
    struct.pack_into("<I", payload, 204, 1)
    header = bytearray(104)
    struct.pack_into(
        "<8sHHHHQQQQQQQQQ",
        header,
        0,
        b"XPOOLC08",
        8,
        104,
        256,
        0,
        3,
        1,
        1,
        1,
        1,
        1,
        100,
        100,
        256,
    )
    header[88:104] = run_id.bytes

    (tmp_path / "metadata.3.1.json").write_bytes(metadata)
    path = tmp_path / "chunks/3/1.xpool"
    path.parent.mkdir(parents=True)
    path.write_bytes(header + payload)
    return path


def test_reads_independent_v7_bytes_without_fabricating_terminal_boundary(tmp_path: Path) -> None:
    write_vector(tmp_path)
    (source,) = read_sources(tmp_path)
    (event,) = source.events
    assert event.kind == 100 and event.operation_sequence == 1
    assert event.raw_time_ns == 100 and event.instance_rank == 0
    with pytest.raises(AssertionError):
        assert_transport_observations(tmp_path, expected_count=1, site="instance")


def test_rejects_truncated_payload(tmp_path: Path) -> None:
    path = write_vector(tmp_path)
    data = bytearray(path.read_bytes())
    del data[-1]
    path.write_bytes(data)
    with pytest.raises(AssertionError):
        read_sources(tmp_path)


def test_rejects_metadata_revision_mismatch(tmp_path: Path) -> None:
    write_vector(tmp_path)
    metadata = tmp_path / "metadata.3.1.json"
    document = json.loads(metadata.read_bytes())
    document["revision"] = 2
    metadata.write_text(json.dumps(document))
    with pytest.raises(AssertionError):
        read_sources(tmp_path)
