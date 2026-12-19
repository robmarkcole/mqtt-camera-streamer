# Home Assistant camera to Pi detection latency

This temporary probe answers two questions. How long does it take to observe a
result in Home Assistant after requesting a still? How much time is left after
the image is available?

The controller runs in a Home Assistant terminal app. It subscribes to a
dedicated event, then requests a still through the Supervisor camera proxy.
It sends the unmodified image directly to a separate Pi over a persistent
mutually authenticated TLS session. The Pi decodes the image, runs the existing
Accuracy detector at a 0.5 threshold and returns counts by class. The controller
fires an `rf_detr_latency_probe` event with the counts and waits for the exact
payload on its WebSocket subscription. Each event includes a run ID, sequence
number, camera entity ID and `test: true`. Empty results also fire an event.
Home Assistant may record these events. The probe saves no pictures.

## Run on your own installation

- Use a trusted LAN and a camera suitable for repeated still requests. The
  worker uses a temporary TCP port reachable from the HA host. Both SSH
  destinations must already have verified host keys and non-interactive
  authentication. The launcher needs Bash, OpenSSL 3, tar, SSH and the
  project's locked development environment on your workstation.
- On the Pi, prepare a checkout with the [Accuracy model](../models.md) in
  its standard location, plus `uv sync --locked --no-dev`. The scripts are
  copied temporarily, and the detector imports come from that checkout.
- The HA OS terminal app must have Python 3.12 or newer, tar, and authorised
  Core API access through the Supervisor proxy. This test uses the app's
  Supervisor credential in place. It has administrator-level privileges.
  Never copy it to the worker. Only run the probe in a trusted app.
- Use SSH aliases or user@host destinations. Set `HA_KEY` to the HA SSH
  identity path if required. The Pi checkout path must be absolute without
  spaces. Use the Pi's LAN IPv4 address as `PI_IP`.

From the workstation checkout, replace the example values and run:

```sh
mkdir -p work
export PI_SSH=pi-worker HA_SSH=ha-terminal
export PI_IP=192.0.2.10 PI_REPO=/opt/mqtt-camera-streamer
export CAMERA=camera.driveway
SAMPLES=60 INTERVAL=1 uv run --locked bash scripts/run-ha-latency.sh >work/paced.json
SAMPLES=60 INTERVAL=0 uv run --locked bash scripts/run-ha-latency.sh >work/burst.json
```

The launcher prepares short-lived credentials and transfers the pure Python
websockets client from the local development install. It removes temporary
files on exit. If an SSH session fails, check any temporary paths reported.
Only the results return to the workstation. Keep reports private if they
identify a camera or record sensitive activity.

## Reading the report

All end-to-end times use a single monotonic clock on the HA host. The first
request is reported separately. Model loading, initial TLS connection and
WebSocket setup precede the first request. A non-zero interval specifies a
minimum time between request starts. Requests never overlap.

| Field | Measurement |
|---|---|
| `total_ms` | Just before camera GET to receipt of the matching event, independently of the publish acknowledgement |
| `camera_ms` | Camera GET through receipt of the complete image |
| `after_image_ms` | Image available to matching event |
| `worker_roundtrip_ms` | Transfer to worker through receipt and parsing of its result |
| `decode_ms`, `predict_ms` | Worker-side decode and detection durations including pre/postprocessing |
| `transport_and_overhead_ms` | Round trip less decode and detection, including TLS, protocol and scheduling overhead |
| `event_ms` | Worker result parsed to receipt of the event over WebSocket |

Use individual rows for totals. Stage percentiles do not add. The p95 is
nearest-rank. For two sequential results in a burst, subtract the first row's
`request_offset_ms` from the second row's `event_offset_ms`. To avoid overlapping
observations, pair rows 1–2, 3–4 and so on.

This tests single-frame inference. It does not measure image age, waiting for
motion, tracker agreement, an automation or phone delivery. Distinct compressed
payloads do not establish capture time. The launcher is a benchmark tool,
not a persistent integration.
