"""One sequential RF-DETR worker for the temporary Home Assistant latency probe."""

import argparse
import hashlib
import io
import json
import socket
import ssl
import struct
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
from onnx_detector import MODEL_DIRECTORY, PRESETS, load_detector
from PIL import Image

MAX_BYTES = 8 * 1024 * 1024


def process(detector, image):
    start = perf_counter()
    with Image.open(io.BytesIO(image), formats=["JPEG", "PNG", "WEBP"]) as frame:
        if frame.width * frame.height > 16_000_000:
            raise ValueError("Refusing oversized frame")
        rgb = np.asarray(frame.convert("RGB"))
    decoded = perf_counter()
    detections = detector.predict_frame(rgb, threshold=0.5)
    predicted = perf_counter()
    counts = Counter(str(name) for name in detections.data["class_name"])
    return {
        "width": rgb.shape[1],
        "height": rgb.shape[0],
        "counts": dict(counts),
        "decode_ms": round(1000 * (decoded - start), 3),
        "predict_ms": round(1000 * (predicted - decoded), 3),
    }


def serve(reader, writer, detector, metadata):
    def reply(data):
        writer.write(json.dumps(data, allow_nan=False).encode() + b"\n")
        writer.flush()

    reply(metadata)
    while header := reader.read(8):
        sequence, size = struct.unpack("!II", header)
        if not 0 < size <= MAX_BYTES:
            raise ValueError("Invalid frame size")
        image = reader.read(size)
        if len(image) != size:
            raise EOFError("Truncated image")
        reply({"sequence": sequence, **process(detector, image)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, choices=range(1, 5), default=4)
    parser.add_argument(
        "--model", type=Path, default=MODEL_DIRECTORY / PRESETS["accuracy"]["path"]
    )
    parser.add_argument(
        "--listen",
        help="IPv4 address for a one-client mutual TLS session instead of stdio",
    )
    parser.add_argument("--tls-dir", type=Path)
    args = parser.parse_args()
    start = perf_counter()
    detector = load_detector(args.model, threads=args.threads, preset="accuracy")
    metadata = {
        "load_ms": round(1000 * (perf_counter() - start), 3),
        "detector": "RF-DETR Nano static INT8",
        "model_sha256": hashlib.sha256(args.model.read_bytes()).hexdigest(),
        "threads": args.threads,
        "threshold": 0.5,
    }
    if not args.listen:
        serve(sys.stdin.buffer, sys.stdout.buffer, detector, metadata)
        return
    if not args.tls_dir:
        parser.error("--listen requires --tls-dir")
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.verify_mode = ssl.CERT_REQUIRED
    ctx.load_verify_locations(cafile=str(args.tls_dir / "ca.pem"))
    ctx.load_cert_chain(args.tls_dir / "worker.pem", args.tls_dir / "worker.key")
    with socket.socket() as listener:
        listener.bind((args.listen, 0))
        listener.listen(1)
        listener.settimeout(90)
        print(listener.getsockname()[1], flush=True)
        conn, _ = listener.accept()
    with conn:
        conn.settimeout(45)
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        with (
            ctx.wrap_socket(conn, server_side=True) as session,
            session.makefile("rwb") as stream,
        ):
            serve(stream, stream, detector, metadata)


if __name__ == "__main__":
    main()
