# mqtt-camera-streamer

Turn a USB webcam or RTSP source into Home Assistant presence sensors,
object counts, vehicle events and annotated snapshots over MQTT. One headless
Python process runs detection and tracking locally on the CPU. Add an RTSP
preview, plate recognition or recording as needed.

**Raspberry Pi 5 (4 GB)** is the performance baseline. For a 640×480 webcam,
start with the Speed preset, two ONNX threads and a 10 FPS target for both
detection and RTSP. This delivered 9.98 FPS for each in a one-minute local
test with MQTT enabled. See the [Pi 5 settings and Pi 3/4 comparison](#benchmark).

| Preset | Model | Purpose |
| --- | --- | --- |
| **Speed** (default) | YOLOX Nano FP32 | Faster detection on a Raspberry Pi |
| **Accuracy** | RF-DETR Nano static INT8 | Higher measured detection accuracy |

[Supervision](https://supervision.roboflow.com/) draws annotations and
[ByteTrack](https://trackers.roboflow.com/develop/trackers/bytetrack/) tracks
objects across frames. [FastALPR](https://github.com/ankandrew/fast-alpr)
adds optional plate recognition and watchlist matching. Home Assistant's
[MQTT integration](https://www.home-assistant.io/integrations/mqtt/)
discovers the camera and sensors. Prepare models on a development computer
and run them on the Pi with ONNX Runtime, without PyTorch or a GPU.

## See it working

Actual Pi inference on public stock images, displayed in Home Assistant. The
stock view is clearly separate from the live webcam: four tracked vehicles and
plate **5AU5341** with an exact watchlist match, plus three vehicles in the Rome
photo. The examples repeat still images to exercise confirmation and suppression.
Nano labels the foreground car as `truck`; that prediction is shown unchanged.

![Home Assistant stock-image demonstration](docs/images/vehicle-demo/home-assistant-stock-demo.jpg)

Vehicle, plate and watched-plate events arrive in Home Assistant's native event
entity, once per confirmed track/reading rather than on every frame:

![Home Assistant MQTT vehicle event history](docs/images/vehicle-demo/home-assistant-events.jpg)

[Reproduce the demo](docs/stock-demo.md) · [Image credits and licenses](examples/images/README.md)

## Quick start with uv

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run
from the repository root. Python 3.12 is pinned in `.python-version`. Prepare or
copy the chosen ONNX model using [model setup](docs/models.md).

```sh
uv sync --locked --no-dev
cp config/onnx.yml config/onnx.local.yml
```

Edit `preset: speed` or `preset: accuracy`, camera source, broker host/port and
camera ID in the local file. Verify the
external webcam index rather than assuming it is `0`:

```sh
uv run --locked --no-dev scripts/check-opencv-cameras.py
```

Set `MQTT_USERNAME` and `MQTT_PASSWORD` in the environment when authentication is
required. These are broker credentials, not Home Assistant API tokens. The
[Home Assistant Mosquitto app](https://github.com/home-assistant/app-mosquitto)
requires credentials. Configure Home Assistant's MQTT integration on the same
broker with discovery enabled.

```sh
uv run --locked --no-dev scripts/onnx_camera.py --config config/onnx.local.yml
# Stop after ten predictions for a smoke test:
uv run --locked --no-dev scripts/onnx_camera.py --config config/onnx.local.yml --max-frames 10
```

Home Assistant discovers one device per camera with presence sensors, counts
and a snapshot camera. Two-frame confirmation and configurable presence
holds reduce flicker. Counts reflect the current frame.

### Raspberry Pi 5 starting settings

The sample configuration starts at 2 FPS with MQTT snapshots. For the tested
10 FPS setup, configure an [RTSP server](docs/images-and-rtsp.md#optional-mediamtx-on-the-pi),
set `RTSP_PUBLISH_URL` and merge these settings into `config/onnx.local.yml`.
Keep your camera source, camera ID and broker settings.

```yaml
preset: speed
onnx_threads: 2
max_fps: 10
lpr:
  enabled: false
images:
  transport: both
  annotate: true
  max_width: 640
  interval_seconds: 1
  rtsp_fps: 10
```

For MQTT alone, keep `images.transport: mqtt` and skip the RTSP server.
The snapshot interval sets a minimum gap between JPEGs. Predictions can
arrive more frequently.

## Guides

| Task | Guide |
| --- | --- |
| Headless Raspberry Pi, uv and systemd | [Raspberry Pi deployment](docs/raspberry-pi.md) |
| Configuration, tracking and MQTT discovery | [ONNX and Home Assistant](docs/onnx-home-assistant.md) |
| MQTT snapshots, RTSP, SSH preview and file-backed SQLite | [Images and RTSP](docs/images-and-rtsp.md) |
| Vehicle events, watched plates and automations | [Vehicle events](docs/vehicle-events.md) |
| Pretrained plate detection and OCR | [License plates](docs/license-plates.md) |
| Public-image demo and dashboard configuration | [Stock demo](docs/stock-demo.md) |
| Speed/Accuracy selection and model preparation | [Model presets](docs/models.md) |
| All model and quantization experiments | [Experiment record](docs/experiments/README.md) |
| Dependency reduction and deployment ideas | [Dependencies and performance](docs/dependencies.md) |
| Original MQTT frame-streaming scripts | [Legacy examples](docs/legacy.md) |

## Person present and person left

Tracking lets automations react to changes in presence instead of triggering on
every frame. By default, a person needs two consecutive observations to become a
confirmed track. A configurable hold keeps presence on through brief detection
gaps, reducing flicker and repeated notifications.

For example, merge these settings into your camera configuration:

```yaml
tracking:
  enabled: true
  minimum_consecutive_frames: 2
presence:
  hold_seconds_by_class:
    person: 10
```

Use the discovered person binary sensor in a Home Assistant automation, replacing
the entity ID with your camera's actual ID:

```yaml
alias: Camera person presence changed
triggers:
  - trigger: state
    entity_id: binary_sensor.usb_camera_person_detected
    from: "off"
    to: "on"
    id: present
  - trigger: state
    entity_id: binary_sensor.usb_camera_person_detected
    from: "on"
    to: "off"
    id: left
actions:
  - action: persistent_notification.create
    data:
      title: Camera
      message: "{{ 'Person present' if trigger.id == 'present' else 'Person left' }}"
```

This notifies once when confirmed presence starts, then once when no confirmed
person has been seen for ten seconds (evaluated on the next processed frame).
Another person or a recovered track extends the same presence episode. “Person
left” means no person is currently observed after that hold, not verified physical
departure or identification of a particular person. Camera outages become
`unavailable`; the explicit `on` → `off` trigger does not label them as departures.
MQTT state continues to refresh normally; these notifications come from Home
Assistant state changes, not dedicated person event messages. See
[tracking and hold-time details](docs/onnx-home-assistant.md#tracking-and-presence-hold-times).

## Vehicle events and plates

Cache the pretrained ONNX models, enable `lpr.enabled` in the local configuration,
and run the same service:

```sh
uv run --locked --no-dev scripts/download-plate-models.py --config config/onnx.local.yml
uv run --locked --no-dev scripts/onnx_camera.py --config config/onnx.local.yml
```

Home Assistant automatically discovers the snapshot camera, counts, held presence,
object details, historical plate readings and a vehicle event entity.

| Event | Meaning |
| --- | --- |
| `vehicle_detected` | New confirmed vehicle track |
| `vehicle_lost` | Track no longer observed for the configured timeout |
| `plate_recognized` | Repeated matching OCR confirmed a plate |
| `watched_plate_detected` | Confirmed plate exactly matched a configured alias |

Events are transient MQTT messages under `mqtt_camera/<camera_id>/events`.
Confirmed plates also retain the existing `plate/events` topic and latest `plate`
state. Plate events include confidence, box centre and a vehicle type/track link
when a containing vehicle box is available. Region, make/model, colour and
orientation are not inferred by the current local models.

```yaml
lpr:
  enabled: true
  watched_plates:
    AB12CDE: Family car
images:
  transport: mqtt
  annotate: true
```

Read [event payloads and automation examples](docs/vehicle-events.md). Vehicle loss
is not proof of physical departure; held presence is a separate signal. OCR
consensus, exact watchlist matching and cooldown prevent repeated plate triggers.

## Benchmark

### Live Raspberry Pi 5 performance

**10 FPS with two ONNX threads** is a good starting point for simultaneous
detection and preview. The Pi 5 delivered 599 consecutive MQTT predictions
and 599 decoded RTSP frames in 60 seconds, using about 1.3 CPU cores for
the camera process. Raising both targets to 15 FPS produced more detections.
At 20 FPS the encoder repeated the latest annotated image between predictions,
so the extra video frames did not translate into more detections.

| Detection / RTSP target (FPS) | ONNX threads | Detection FPS | RTSP FPS | Camera CPU (cores) | Peak CPU temp |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 / 2 | 2 | 1.00 | 2.00 | 0.27 | 51.3°C |
| 5 / 5 | 2 | 5.00 | 5.00 | 0.71 | 55.7°C |
| **10 / 10** | **2** | **9.98** | **9.98** | **1.32** | **60.6°C** |
| 15 / 15 | 2 | 14.55 | 14.95 | 1.92 | 65.0°C |
| 20 / 20 | 2 | 14.28 | 19.93 | 1.96 | 65.6°C |
| 20 / 20 | 4 | 14.90 | 19.88 | 2.64 | 68.3°C |

At the 20 FPS target, [four threads](docs/experiments/pi5.md#two-versus-four-onnx-threads-at-20-fps)
delivered 4.3% more predictions for 35% more camera CPU time. Even the
fastest capture and detection took 53.1 ms, exceeding the 50 ms frame budget.

Each [live test](docs/experiments/pi5.md#live-mqtt-and-rtsp-benchmark)
used the Speed preset, a 640×480 USB webcam, annotated MQTT snapshots and
H.264 RTSP, with plate recognition off. Each configuration ran once for
60 seconds after warmup. The broker, server and readers ran on the Pi.
No throttling was observed. Live scenes varied, and these tests exclude
Wi-Fi delivery and Home Assistant playback.

### Pi 5 compared with older boards

On the same recordings, the Pi 5 ran Speed detection and tracking about
**3.2× faster than the Pi 4**. The table shows median pipeline FPS over
two runs with four detector threads and two plate-model threads. These
tests exclude MQTT, media output and rate caps. The OCR workload uses a
different recording and scans every frame.

| Preset | Workload | Pi 5 (4 GB) | Pi 4 (4 GB) | Pi 3 (1 GB) |
| --- | --- | ---: | ---: | ---: |
| Speed | Detection + tracking | **14.06** | 4.33 | 1.49 |
| Accuracy | Detection + tracking | **2.78** | 0.65 | 0.25 |
| Speed | Detection + tracking + OCR | **6.76** | 1.75 | 0.56 |
| Accuracy | Detection + tracking + OCR | **2.48** | 0.57 | 0.23 |

The [Pi 3](docs/experiments/pi3.md) experienced undervoltage and throttling.
Software versions and background workloads differed across boards. See the
[Pi 5 measurements](docs/experiments/pi5.md) and [Pi 4 comparison](docs/experiments/README.md#latest-matched-comparison)
for protocols and results.

### Measure Home Assistant to Pi latency

The [two-host latency probe](docs/experiments/ha-pi-latency.md) requests a
snapshot from an existing Home Assistant camera, sends the compressed image
directly to a separate Pi running RF-DETR Nano and waits for the matching test
event on the Home Assistant event bus. It needs no MQTT broker.

### Benchmark your own recording

Use a representative recording to compare machines without opening a webcam or
requiring an MQTT broker:

```sh
uv run --locked --no-dev scripts/benchmark.py --config config/onnx.local.yml \
  --source /path/to/recording.mp4 --warmup 5 --frames 100 \
  --lpr off --output work/benchmark-detection.json
uv run --locked --no-dev scripts/benchmark.py --config config/onnx.local.yml \
  --source /path/to/recording.mp4 --warmup 5 --frames 100 \
  --lpr every-frame --output work/benchmark-plates.json
```

Reports include warm steady-state p50/p95 stage latency, observed pipeline FPS,
model load time, model hash, versions, CPU time and peak process RSS. Pi telemetry
is included when available. This measures capture/decode plus inference and
tracking, with optional plate scans; MQTT, JPEG encoding, recording, RTSP output
and the service's rate-limit sleep are excluded. These results are not model-only FPS or a promise of Pi performance.

## Development

```sh
uv sync --locked
uv run pytest -q
uv run ruff check scripts/onnx_camera.py scripts/onnx_detector.py scripts/yolox_detector.py scripts/plates.py scripts/media.py scripts/vehicle_events.py scripts/demo.py scripts/benchmark.py tests
```

Dependencies live in `pyproject.toml` and `uv.lock`. Use `uv add`, `uv remove` or
`uv lock` to change them and commit the lockfile. `uv sync --locked --no-dev`
prepares a runtime environment; repeat `--no-dev` with `uv run` on that host.
Imutils and Datasette remain opt-in legacy/workstation extras. No web viewer,
screen capture or YouTube download package is required by the runtime.
Install model export extras only when exporting or comparing models; use
`uv sync --locked --no-dev` on the Pi to exclude them and development tools.
RTSP output reuses PyAV (already used by Supervision), with no FFmpeg executable
required; it needs an RTSP server such as the optional standalone MediaMTX binary.

## License

Project code is licensed under the [MIT License](LICENSE). Vendored RF-DETR and
YOLOX helpers retain their Apache-2.0 licenses and notices; stock images retain
their [documented licenses and credits](examples/images/README.md). Dependencies
and pretrained models retain their own licenses. Model provenance and upstream
links are in the plate and dependency guides.
