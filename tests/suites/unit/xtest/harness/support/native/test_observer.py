from __future__ import annotations

import json
import struct
import zlib
from hashlib import sha256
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
            "contract_version": 7,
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
    header = bytearray(128)
    struct.pack_into(
        "<8sHHHHQQQQQQQQQII",
        header,
        0,
        b"XPOOLC07",
        7,
        128,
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
        zlib.crc32(payload),
        0,
    )
    header[96:112] = run_id.bytes
    header[112:128] = sha256(metadata).digest()[:16]
    struct.pack_into("<I", header, 92, zlib.crc32(header))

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


def test_rejects_corrupted_payload(tmp_path: Path) -> None:
    path = write_vector(tmp_path)
    data = bytearray(path.read_bytes())
    data[-1] ^= 1
    path.write_bytes(data)
    with pytest.raises(AssertionError):
        read_sources(tmp_path)


def test_rejects_metadata_hash_mismatch(tmp_path: Path) -> None:
    write_vector(tmp_path)
    metadata = tmp_path / "metadata.3.1.json"
    metadata.write_bytes(metadata.read_bytes() + b"\n")
    with pytest.raises(AssertionError):
        read_sources(tmp_path)
