import json
import struct
from pathlib import Path
from uuid import UUID

from xpool.model import ModelId
from xtest.harness.sglang.serving.graph import read_graph_events

TEST_MODEL_ID = ModelId("test/graph-model")


def test_graph_reader_preserves_registered_template_and_execution(tmp_path: Path) -> None:
    metadata = json.dumps(
        {
            "contract_version": 8,
            "run_id": "11111111-1111-4111-8111-111111111111",
            "producer_id": 3,
            "revision": 1,
            "clock_domain_id": 2,
            "process": {"pid": 101, "runtime_role": "instance"},
            "producers": [{"id": 3, "source": "host"}],
            "generations": [],
            "endpoints": [{"model_id": str(TEST_MODEL_ID)}],
            "graph_templates": [{"owner_producer": 3, "template_sequence": 1, "backend_class": "FixtureBackend"}],
        }
    ).encode()
    (tmp_path / "metadata.3.1.json").write_bytes(metadata)
    chunks = tmp_path / "chunks/3"
    chunks.mkdir(parents=True)
    payload = bytearray(256)
    struct.pack_into("<QQQII", payload, 0, 19, 123, 2, 504, (1 << 3) | (1 << 4))
    struct.pack_into("<QQQ", payload, 64, 3, 1, 7)
    struct.pack_into("<QQ", payload, 216, 1, 1)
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
        19,
        19,
        0,
        0,
        256,
    )
    header[88:104] = UUID("11111111-1111-4111-8111-111111111111").bytes
    (chunks / "1.xpool").write_bytes(header + payload)
    [event] = read_graph_events(tmp_path)
    assert event["event"] == "execute_begin"
    assert event["template_sequence"] == 1
    assert event["execution_sequence"] == 7
    assert event["event_sequence"] == 19
    assert event["backend_class"] == "FixtureBackend"
    assert event["time_ns"] == 123
    assert event["model_id"] == TEST_MODEL_ID
