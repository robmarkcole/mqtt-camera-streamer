# Raspberry Pi 5 benchmarks

On 2026-12-19, the 4 GB Raspberry Pi 5 Model B Rev 1.2 reached **14.06 FPS**
with Speed and **2.78 FPS** with Accuracy for detection and tracking.
Those rates are about 3.2× and 4.3× the respective [Pi 4 results](README.md#latest-matched-comparison).
The boards used the same recordings and detector artifacts, but software
revisions and background workloads differed.

| Workload | Detector threads | Run 1 FPS | Run 2 FPS | Median FPS | Frame p95 (ms) | Peak RSS (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Speed, detection + tracking | 4 | 13.267 | 14.861 | 14.06 | 81.0 | 281.3 |
| Accuracy, detection + tracking | 4 | 2.764 | 2.796 | 2.78 | 372.8 | 439.3 |
| Speed, every-frame OCR | 4 | 6.768 | 6.746 | 6.76 | 152.1 | 251.3 |
| Accuracy, every-frame OCR | 4 | 2.471 | 2.481 | 2.48 | 413.4 | 352.2 |
| Speed, detection + tracking | 2 | 13.515 | 13.491 | 13.50 | 75.7 | 274.2 |

Frame p95 is the median of the two run-level 95th percentiles. Peak RSS
is the higher process memory peak. The two-thread Speed result falls within
the spread of the four-thread runs. These short tests give little reason
to change the two-thread default for Speed.

The Pi ran 64-bit Debian 13.8 with the ondemand CPU governor and automatic
fan control. Across 76 samples taken roughly once per second, CPU temperature
peaked at 64.45°C and fan speed reached 2,970 RPM. All samples and run
endpoints reported `get_throttled=0x0`.

## How to reproduce the runs

Use commit `5536f43` with the locked runtime dependencies, both preset ONNX
artifacts and their manifests, and the pretrained plate models named in
`config/onnx.yml`. The [JSON report](results/2026-12-19-pi5.json) includes
recording and detector SHA-256 hashes, package versions, individual timings
and power flags. Supply local copies of the two recordings at the paths below.
The plate recording is the Pi 4 reference copy.

```sh
uv sync --locked --no-dev
speed=models/yolox-nano/yolox-nano.onnx
accuracy=models/rfdetr-nano/rfdetr-nano-int8-static.onnx
compare() {
  .venv/bin/python scripts/benchmark_models.py --warmup 3 --repeats 2 "$@"
}
compare --models "$speed" "$accuracy" --source work/people-walking.mp4 \
  --frames 20 --output-dir detection
compare --models "$speed" "$accuracy" --source work/pi3/plate-video-pi4.mp4 \
  --frames 16 --lpr every-frame --output-dir ocr
compare --models "$speed" --source work/people-walking.mp4 \
  --frames 20 --onnx-threads 2 --output-dir probe
```

Each run starts a fresh process and discards three warmup frames. The two
presets run in forward then reverse order. The main comparisons use four
detector threads and two plate-model threads. The two-thread Speed probe
runs last, so temperature and run order can affect the comparison.

The pipeline includes video decoding, detection and tracking. The OCR runs
also scan every frame for plates. The recordings differ between workloads,
so the FPS difference cannot isolate the cost of OCR. The benchmark excludes
rate caps, MQTT, annotation, JPEG encoding, storage and RTSP. It measures
short-run throughput. Live camera performance and model accuracy were
outside the scope of this test.

## Live MQTT and RTSP benchmark

The Pi 5 sustained the [Pi 3 production settings](pi3-rtsp.md) for one minute
after warmup with an Alcor USB webcam at 640×480 YUYV. Speed used two detector
threads, tracking, a ten-second presence hold and a one-FPS cap. Plate
recognition and disk storage were off.

| Output | Received in 60 seconds | Rate | Verification |
| --- | ---: | ---: | --- |
| MQTT predictions | 60 | 1.00/s | Consecutive sequence numbers and 60 state messages |
| MQTT annotated JPEGs | 40 | 0.67/s | All decoded at 640×480, longest gap 2.051 s |
| RTSP H.264 | 120 | 2.00 FPS | 640×480, timestamps advanced by 0.5 s per frame |

The encoder repeats the latest image between predictions. JPEG publication
requires at least one second since the previous snapshot. At a one-FPS cap,
variation in processing time can put a frame just inside that interval and
defer the next JPEG until the following prediction.

Capture and detection took 61.3 ms at the median and 79.0 ms at p95.
The camera process averaged 26.8% of one CPU core, with a maximum sampled
RSS of 234.9 MiB. These figures exclude the broker, server and test reader.
The CPU peaked at 51.25°C and the fan reached 1,645 RPM. All 61 one-second
health samples reported zero throttle flags.

To repeat the test, use the same source revision as above and `deploy/pi.yml`
with the webcam's stable device path, a dedicated camera ID, a local broker,
`images.transport: both` and `images.max_width: 640`. Keep JPEG quality 80,
a one-second snapshot interval and two-FPS RTSP. Start Mosquitto 2.0.21 and
MediaMTX 1.21.4 on loopback with separate RTSP publisher and viewer accounts.
Run `scripts/onnx_camera.py` with this configuration and subscribe to the
camera's MQTT topics. After decoding at least six RTSP frames over TCP,
count arrivals for 60 seconds and sample process CPU time and RSS once
per second. The [measurement report](results/2026-12-19-pi5-rtsp.json)
includes timing distributions and the individual server measurements.

All readers ran on the Pi. This test excludes LAN delivery and Home Assistant
playback. The Pi 3 record has only a point-in-time CPU sample under active
throttling, so it cannot support a CPU speedup estimate.

## Live detection and RTSP at 5 FPS

With MQTT enabled, the Pi 5 delivered **300 consecutive predictions and 300
decoded RTSP frames in 60 seconds**. To repeat this run, follow the live
protocol above and change only `max_fps` and `images.rtsp_fps` to 5.
The MQTT snapshot interval stayed at one second.

| Measurement | 1 FPS detection, 2 FPS RTSP | 5 FPS detection, 5 FPS RTSP |
| --- | ---: | ---: |
| MQTT predictions / state messages | 60 / 60 | 300 / 300 |
| MQTT JPEGs | 40 | 56 |
| Longest JPEG gap | 2.051 s | 1.221 s |
| Decoded H.264 frames | 120 | 300 |
| Capture and detection p95 | 79.0 ms | 61.7 ms |
| Camera CPU, % of one core | 26.8% | 71.2% |
| Camera maximum sampled RSS | 234.9 MiB | 229.9 MiB |
| Peak CPU temperature | 51.25°C | 55.65°C |

RTSP presentation timestamps advanced by 200 ms per frame. The longest
observed arrival gap was 246 ms. All 61 health samples showed zero throttle
flags. The two runs used a live scene at different times, so the lower p95
does not establish that raising the cap reduces processing time.

The [5 FPS report](results/2026-12-19-pi5-rtsp-5fps.json) measures local
delivery. It does not establish that every encoded frame shows a distinct
prediction or that Home Assistant can sustain this rate over Wi-Fi.

## Live detection and RTSP at 10 FPS

With MQTT enabled, the local reader received **599 consecutive predictions
and 599 decoded H.264 frames in 60 seconds**, or 9.98 FPS for each stream.
Both counts were one below the nominal 600. Prediction sequence numbers
ran from 30 through 628 without gaps. Video presentation timestamps advanced
by 100 ms throughout, with a maximum arrival gap of 146 ms.

| Measurement | 5 FPS | 10 FPS |
| --- | ---: | ---: |
| MQTT predictions / state messages | 300 / 300 | 599 / 599 |
| MQTT JPEGs | 56 | 59 |
| Longest JPEG gap | 1.221 s | 1.101 s |
| Decoded H.264 frames | 300 | 599 |
| Capture and detection p95 | 61.7 ms | 59.3 ms |
| Camera CPU, % of one core | 71.2% | 132.1% |
| Camera maximum sampled RSS | 229.9 MiB | 232.4 MiB |
| Peak CPU temperature | 55.65°C | 60.60°C |

To reproduce the [10 FPS run](results/2026-12-19-pi5-rtsp-10fps.json),
follow the 5 FPS protocol above and set both `max_fps` and
`images.rtsp_fps` to 10. The one-second JPEG interval stayed in place.
The camera process used about 1.32 CPU cores on average. The fan peaked
at 3,269 RPM and all 61 samples showed zero throttle flags. This short
loopback test measures local delivery and excludes Wi-Fi and Home Assistant.

## Live detection and RTSP at 15 FPS

The Pi 5 delivered **14.55 predictions/s and 14.95 decoded RTSP frames/s**
over 60 seconds. The local MQTT reader received consecutive predictions
39 through 911. Detection fell 27 predictions short of the 900 target, with
no gaps in the received sequence. RTSP presentation timestamps advanced by
1/15 second throughout. The encoder can reuse the latest annotated image,
so the higher video rate does not imply a new prediction for every frame.

| Measurement | 10 FPS target | 15 FPS target |
| --- | ---: | ---: |
| MQTT predictions / state messages | 599 / 599 | 873 / 873 |
| MQTT JPEGs | 59 | 58 |
| Decoded H.264 frames | 599 | 897 |
| Capture and detection p95 | 59.3 ms | 62.8 ms |
| Camera CPU, % of one core | 132.1% | 191.9% |
| Camera maximum sampled RSS | 232.4 MiB | 232.6 MiB |
| Peak CPU temperature | 60.60°C | 65.00°C |

At 15 FPS each iteration has 66.7 ms. Capture and detection alone took
59.9 ms at the median, leaving about 6.8 ms for tracking, publishing and
media work on the main thread. The fan reached 3,432 RPM and all 61 samples
reported zero throttle flags.

To repeat the [15 FPS run](results/2026-12-19-pi5-rtsp-15fps.json), use
the 10 FPS protocol with both `max_fps` and `images.rtsp_fps` set to 15.
The MQTT JPEG interval remained one second. The run used local readers
and did not measure sustained Wi-Fi or Home Assistant delivery.

## Live detection and RTSP at 20 FPS

The Pi 5 delivered **14.28 predictions/s and 19.93 decoded RTSP frames/s**
over 60 seconds. Capture and detection alone exceeded the 50 ms available
at 20 FPS on all 857 predictions. The fastest took 57.3 ms and the median
was 61.1 ms, before tracking, publishing and annotation.

| Measurement | 15 FPS target | 20 FPS target |
| --- | ---: | ---: |
| MQTT predictions / state messages | 873 / 873 | 857 / 857 |
| MQTT JPEGs | 58 | 57 |
| Decoded H.264 frames | 897 | 1,196 |
| Capture and detection p95 | 62.8 ms | 64.6 ms |
| Camera CPU, % of one core | 191.9% | 195.5% |
| Camera maximum sampled RSS | 232.6 MiB | 232.5 MiB |
| Peak CPU temperature | 65.00°C | 65.55°C |

The MQTT reader received consecutive prediction numbers 38 through 894.
RTSP presentation timestamps advanced by 50 ms throughout. The encoder
reuses the latest annotated image between predictions, so raising the
target increased video output without increasing detection throughput.
These short runs used a changing live scene. The small difference in
prediction counts does not establish a slowdown.

To reproduce the [20 FPS run](results/2026-12-19-pi5-rtsp-20fps.json),
follow the 15 FPS protocol and set both `max_fps` and `images.rtsp_fps`
to 20. The MQTT JPEG interval stayed at one second. The fan reached
3,451 RPM and all 61 health samples showed zero throttle flags. Readers
ran locally on the Pi, excluding Wi-Fi and Home Assistant delivery.

## Two versus four ONNX threads at 20 FPS

The [four-thread run](results/2026-12-19-pi5-rtsp-20fps-4t.json) delivered
4.3% more predictions than the [two-thread run](results/2026-12-19-pi5-rtsp-20fps.json)
while using 35.1% more camera CPU time. Two threads remain a reasonable
default when CPU headroom matters. Each configuration ran once for 60 seconds
against a changing live scene, so the size of the gain may vary.

| Measurement | Two threads | Four threads |
| --- | ---: | ---: |
| Predictions per second | 14.28 | 14.90 |
| Decoded RTSP frames per second | 19.93 | 19.88 |
| MQTT predictions / state messages | 857 / 857 | 894 / 894 |
| MQTT JPEGs | 57 | 58 |
| Decoded H.264 frames | 1,196 | 1,193 |
| Median capture and detection | 61.1 ms | 57.6 ms |
| RTSP arrival gap p95 | 55 ms | 92 ms |
| Camera CPU, % of one core | 195.5% | 264.2% |
| Camera maximum sampled RSS | 232.5 MiB | 234.8 MiB |
| Peak CPU temperature | 65.55°C | 68.30°C |

To reproduce, change only `onnx_threads` to 4 in the 20 FPS configuration
above. The first reader connected before the RTSP path was available. On
restart the test waited for 20 predictions before connecting the reader,
then began timing after decoding at least six frames.

All 894 capture and detection times exceeded 50 ms, with a minimum of
53.1 ms. MQTT prediction numbers ran from 43 to 936 without gaps. RTSP
presentation timestamps advanced by 50 ms even though local frame arrivals
were less regular. The fan reached 5,069 RPM and all 61 samples reported
zero throttle flags. Both tests used local readers on the Pi.
