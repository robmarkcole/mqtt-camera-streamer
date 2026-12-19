"""Measure HA camera request to matching WebSocket event through a remote Pi."""

import argparse
import hashlib
import json
import math
import re
import socket
import ssl
import statistics
import struct
import uuid
from collections import Counter
from datetime import UTC, datetime
from http.client import HTTPConnection
from pathlib import Path
from time import perf_counter, sleep

from websockets.sync.client import connect

EVENT = "rf_detr_latency_probe"
LIMIT = 8 * 1024 * 1024
STAGES = (
    "camera_ms",
    "worker_roundtrip_ms",
    "decode_ms",
    "predict_ms",
    "transport_and_overhead_ms",
    "event_ms",
    "after_image_ms",
    "total_ms",
)


def summarize(rows):
    if not rows:
        return {}
    stats = {}
    for field in STAGES:
        data = sorted(r[field] for r in rows)
        stats[field] = {
            "p50": round(statistics.median(data), 3),
            "p95": data[math.ceil(0.95 * len(data)) - 1],
            "maximum": data[-1],
        }
    return stats


def receive(ws, timeout=10):
    return json.loads(ws.recv(timeout=timeout))


def subscribe(ws, token):
    if receive(ws)["type"] != "auth_required":
        raise RuntimeError("Missing Home Assistant handshake")
    ws.send(json.dumps({"type": "auth", "access_token": token}))
    auth = receive(ws)
    if auth["type"] != "auth_ok":
        raise RuntimeError("Home Assistant authentication failed")
    ws.send(json.dumps({"id": 1, "type": "subscribe_events", "event_type": EVENT}))
    result = receive(ws)
    if result.get("id") != 1 or not result.get("success"):
        raise RuntimeError("Could not subscribe to test events")
    return auth.get("ha_version")


def publish_and_wait(ws, seq, payload):
    """Timestamp the observed event, even if the command acknowledgement is later."""
    command = {
        "id": seq + 2,
        "type": "fire_event",
        "event_type": EVENT,
        "event_data": payload,
    }
    ws.send(json.dumps(command))
    deadline = perf_counter() + 10
    ack = False
    seen = None
    while not ack or seen is None:
        remaining = deadline - perf_counter()
        if remaining <= 0:
            raise TimeoutError("Missing event or acknowledgement")
        msg = receive(ws, remaining)
        if msg.get("type") == "result" and msg.get("id") == command["id"]:
            if not msg.get("success"):
                raise RuntimeError("Home Assistant rejected the event")
            ack = True
        if msg.get("type") == "event" and msg.get("id") == 1:
            event = msg["event"]
            if (
                seen is None
                and event.get("event_type") == EVENT
                and event.get("data") == payload
            ):
                seen = perf_counter()
    return seen


def get_image(ha, camera, headers):
    ha.request("GET", "/core/api/camera_proxy/" + camera, headers=headers)
    response = ha.getresponse()
    if response.status != 200 or not response.getheader("Content-Type", "").startswith(
        "image/"
    ):
        raise RuntimeError(f"Camera image unavailable (HTTP {response.status})")
    data = response.read(LIMIT + 1)
    if not 0 < len(data) <= LIMIT:
        raise ValueError("Invalid camera image length")
    return data


def analyze(stream, seq, image):
    stream.write(struct.pack("!II", seq, len(image)) + image)
    stream.flush()
    result = json.loads(stream.readline(65536))
    if result["sequence"] != seq:
        raise RuntimeError("Out-of-order worker result")
    return result


def measure(ha, headers, ws, stream, camera, run, seq, origin):
    t0 = perf_counter()
    image = get_image(ha, camera, headers)
    t1 = perf_counter()
    result = analyze(stream, seq, image)
    t2 = perf_counter()
    payload = {
        "run_id": run,
        "sequence": seq,
        "test": True,
        "camera": camera,
        "counts": result["counts"],
    }
    seen = publish_and_wait(ws, seq, payload)
    return {
        **result,
        "bytes": len(image),
        "request_offset_ms": round((t0 - origin) * 1000, 3),
        "event_offset_ms": round((seen - origin) * 1000, 3),
        "after_image_ms": round((seen - t1) * 1000, 3),
        "camera_ms": round((t1 - t0) * 1000, 3),
        "worker_roundtrip_ms": round((t2 - t1) * 1000, 3),
        "transport_and_overhead_ms": round(
            (t2 - t1) * 1000 - result["decode_ms"] - result["predict_ms"], 3
        ),
        "event_ms": round((seen - t2) * 1000, 3),
        "total_ms": round((seen - t0) * 1000, 3),
    }, hashlib.sha256(image).digest()


def run(args):
    token = Path("/run/s6/container_environment/SUPERVISOR_TOKEN").read_text().strip()
    headers = {"Authorization": "Bearer " + token}
    ctx = ssl.create_default_context(cafile=str(args.tls_dir / "ca.pem"))
    ctx.load_cert_chain(args.tls_dir / "client.pem", args.tls_dir / "client.key")
    run_id = uuid.uuid4().hex
    ha = HTTPConnection("supervisor", timeout=15)
    rows = []
    errors = []
    hashes = set()
    try:
        with (
            socket.create_connection((args.worker, args.port), timeout=15) as conn,
            ctx.wrap_socket(conn, server_hostname=args.worker) as secure,
            secure.makefile("rwb") as stream,
            connect(
                "ws://supervisor/core/websocket",
                additional_headers=headers,
                proxy=None,
                open_timeout=10,
            ) as ws,
        ):
            secure.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            metadata = json.loads(stream.readline(65536))
            version = subscribe(ws, token)
            started = datetime.now(UTC).isoformat()
            origin = perf_counter()
            for seq in range(args.samples + 1):
                begin = perf_counter()
                try:
                    row, digest = measure(
                        ha, headers, ws, stream, args.camera, run_id, seq, origin
                    )
                except (OSError, RuntimeError, ValueError) as exc:
                    errors.append({"sequence": seq, "error": type(exc).__name__})
                    break  # Don't reuse a partially consumed request stream.
                if seq:
                    hashes.add(digest)
                rows.append(row)
                if seq < args.samples:
                    sleep(max(0, args.interval - (perf_counter() - begin)))
    finally:
        ha.close()

    warm = rows[1:]
    return {
        "version": 1,
        "started_utc": started,
        "run_id": run_id,
        "ha_version": version,
        "camera": args.camera,
        "worker": metadata,
        "interval_s": args.interval,
        "event_type": EVENT,
        "warm_requested": args.samples,
        "warm_completed": len(warm),
        "first_request": rows[0] if rows else None,
        "errors": errors,
        "warm_distinct_payloads": len(hashes),
        "warm_nonempty": sum(bool(row["counts"]) for row in warm),
        "warm_label_frequency": dict(Counter(k for row in warm for k in row["counts"])),
        "warm_stats": summarize(warm),
        "warm_samples": warm,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", required=True)
    parser.add_argument("--port", required=True, type=int)
    parser.add_argument("--tls-dir", type=Path, required=True)
    parser.add_argument("--camera", required=True)
    parser.add_argument("--samples", type=int, default=30)
    parser.add_argument("--interval", type=float, default=1.0)
    args = parser.parse_args()
    if not re.fullmatch(r"camera\.[a-z0-9_]+", args.camera):
        parser.error("Expected a camera entity ID")
    if not (1 <= args.samples <= 300 and 0 <= args.interval <= 15):
        parser.error("Use 1–300 samples and an interval of 0–15 seconds")
    report = run(args)
    print(json.dumps(report, indent=2))
    if report["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
