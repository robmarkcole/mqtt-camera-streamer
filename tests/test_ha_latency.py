"""Test timing and event correlation without credentials or camera hardware."""

import io
import json
import struct
from types import SimpleNamespace

import ha_latency as client
import pi_latency_worker as worker
import pytest
from PIL import Image


def test_probe_uses_real_event_not_ack(monkeypatch):
    payload = {"run_id": "run", "sequence": 7}
    event = {
        "type": "event",
        "id": 1,
        "event": {"event_type": client.EVENT, "data": payload},
    }
    other = {
        "type": "event",
        "id": 1,
        "event": {"event_type": client.EVENT, "data": dict(payload, sequence=6)},
    }
    ack = {"type": "result", "id": 9, "success": True}
    time = [0]
    monkeypatch.setattr(client, "perf_counter", lambda: time[0])
    for messages, expected in [([ack, other, event], 3), ([event, ack], 1)]:
        time[0] = 0

        def recv(timeout, messages=messages):
            assert timeout > 0
            time[0] += 1
            return json.dumps(messages.pop(0))

        ws = SimpleNamespace(send=lambda message: None, recv=recv)
        assert client.publish_and_wait(ws, 7, payload) == expected
        assert not messages


def test_measure_endpoints(monkeypatch):
    times = iter([10, 10.125, 10.550])
    monkeypatch.setattr(client, "perf_counter", lambda: next(times))
    monkeypatch.setattr(client, "get_image", lambda *a: b"image")
    monkeypatch.setattr(
        client, "analyze", lambda *a: {"decode_ms": 20, "predict_ms": 375, "counts": {}}
    )
    monkeypatch.setattr(client, "publish_and_wait", lambda *a: 10.555)
    result, _ = client.measure(None, None, None, None, "camera.test", "test", 1, 9)
    assert result["request_offset_ms"] == 1000
    assert result["event_offset_ms"] == 1555
    assert result["total_ms"] == 555
    assert result["after_image_ms"] == 430
    assert result["event_ms"] == 5
    assert result["transport_and_overhead_ms"] == 30


def test_percentiles():
    rows = [dict.fromkeys(client.STAGES, n) for n in range(1, 21)]
    assert client.summarize(rows)["total_ms"] == {"p50": 10.5, "p95": 19, "maximum": 20}


def test_round_trip_with_fake_detector():
    b = io.BytesIO()
    Image.new("RGB", (24, 12)).save(b, format="JPEG")
    image = b.getvalue()

    def predict(rgb, threshold):
        assert rgb.shape == (12, 24, 3)
        assert threshold == 0.5
        return SimpleNamespace(data={"class_name": ["person", "car", "car"]})

    request = io.BytesIO(struct.pack("!II", 45, len(image)) + image)
    reply = io.BytesIO()
    worker.serve(
        request, reply, SimpleNamespace(predict_frame=predict), {"ready": True}
    )
    ready, result = map(json.loads, reply.getvalue().splitlines())
    assert ready["ready"]
    assert result["sequence"] == 45
    assert result["counts"] == {"person": 1, "car": 2}


@pytest.mark.parametrize("size", [0, worker.MAX_BYTES + 1])
def test_refuses_invalid_length(size):
    with pytest.raises(ValueError, match="Invalid frame size"):
        worker.serve(io.BytesIO(struct.pack("!II", 0, size)), io.BytesIO(), None, {})


def test_truncated_frame():
    with pytest.raises(EOFError):
        worker.serve(
            io.BytesIO(struct.pack("!II", 1, 8) + b"short"), io.BytesIO(), None, {}
        )
