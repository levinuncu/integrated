## Code Structure

- `/base_station/`: Contains the applications running on the base station.
- `/drone/`: Contains the applications running on the drone.

## Base Station

- `base_station/video-receiver/`: Receives the RGB and thermal H.264 streams via separate instances and forwards them to MediaMTX for recording and WebRTC playback.
- `base_station/mediamtx.yml`: Configures the MediaMTX server to receive the forwarded video stream and make it available to browsers and other devices via WebRTC.

### Drone

- `/drone/camera-pipeline/`: Captures RGB camera frames and thermal sensor data. Both cameras have an H.264 video branch with local 10-minute rolling recording and RTP/UDP streaming to the base station. The AI branch resizes and samples RGB frames, synchronizes them with the original thermal measurements, and sends the combined frames to the image-recognition service via ZeroMQ.
- `/drone/image-recognition/`: Receives synchronized RGB frames and thermal data via ZeroMQ. Runs image-recognition models to detect people, body positions, movement, fire, and potential heat sources. Produces structured detection results containing frame IDs and timestamps for further processing.

## Local Testing

```sh
docker compose -f base_station/compose.yaml up --build -d
docker compose -f drone/compose.yaml up --build -d
```

The drone container requires Raspberry Pi camera and I2C hardware.
Open http://localhost:8080/ for both live streams and detections, or view the
individual WebRTC players at http://localhost:8889/drone/ and
http://localhost:8889/thermal/.

## Thermal Video and Rolling Buffers

The thermal sensor's 32×24 temperature array is rendered with a fixed
black/blue/cyan/yellow/red/white palette and enlarged to 320×240 using nearest-neighbour
scaling. This does not add sensor detail. Invalid temperatures appear magenta;
values outside the configured range are clipped. The AI still receives the
original temperatures. The recorded H.264 video is a visualization, not a
radiometric archive from which exact temperatures can be recovered.
With the default 0–100 °C range, 20 °C is blue, 40 °C cyan, 60 °C yellow,
and 80 °C red. This color mapping does not change heat detection thresholds.

| Stream | Base station UDP input | Internal MediaMTX UDP input | WebRTC path |
| --- | --- | --- | --- |
| RGB | 5004 | 5006 | `/drone` |
| Thermal | 5007 | 5008 | `/thermal` |

On the drone, set `VIDEO_RECEIVER_HOST` to the base station IP. Thermal uses the
same host unless `THERMAL_RECEIVER_HOST` is set separately. The thermal UDP input
can be changed with `THERMAL_RECEIVER_PORT` on both machines. Allow both video
UDP ports through the base station firewall. Configure the base station's
reachable IP in `webrtcAdditionalHosts` in `base_station/mediamtx.yml` and allow
the existing WebRTC ports (8889/TCP, 8189/UDP or TCP).

Thermal settings in `drone/compose.yaml`:

- `THERMAL_FPS`: requested capture/video rate (default 8; actual rate depends on sensor).
- `THERMAL_BITRATE_KBPS`: H.264 bitrate (default 512).
- `THERMAL_VIDEO_MIN_C` / `THERMAL_VIDEO_MAX_C`: fixed color range (default 0 / 100 °C).
- `RECORD_SEGMENT_SECONDS` / `RECORD_KEEP_SECONDS`: local segment length and
  retention for both streams (default 10 / 600 seconds).

The drone stores separate `rgb-*.mp4` and `thermal-*.mp4` segments under
`drone/data/recordings/`. MediaMTX stores the streams under
`base_station/data/recordings/drone/` and `base_station/data/recordings/thermal/`,
with 10-second segments and `recordDeleteAfter: 10m` for each path. Retention is
approximate at segment boundaries and cleanup intervals. MediaMTX playback
remains available on port 9996 for both paths.

## Recordings Page

http://localhost:8080/recordings (also `/recordings.html`) plays the last 10 minutes recorded by
MediaMTX (RGB or thermal) together with the stored AI results as bounding boxes.
nginx (`base_station/nginx.conf`) makes both available on port 8080:

- `/playback/` is proxied to the MediaMTX playback server (`/list`, `/get`).
- `/api/records.jsonl` is the result receiver's rolling 10-minute JSONL file
  (`base_station/data/imr_records/records.jsonl`).

Choose a time range and click “Laden”. The clip is loaded completely into the
browser (MediaMTX does not support range requests), so the full 10 minutes of
RGB video are about 375 MB at 5 Mbit/s. The timeline below the video shows when
persons, heat sources and fire/smoke were detected; click it to jump. The page
can download the clip as `.mp4` and the matching AI results as `.json`.

AI timestamps come from the drone clock, recordings from the base station clock.
Keep both clocks synchronized (e.g. NTP/chrony on the Pi with the base station
as server). The result receiver adds `received_at_ns` to each stored record; the
page warns if the clocks differ by more than one second. Small differences can
be corrected with the sync offset slider.

## Scene Analysis

The live page's analysis button shows the current step and elapsed time while
loading AI records, extracting RGB/thermal snapshots and waiting for OpenRouter.
`GET /api/analyze/status` exposes the service status. The progress bar tracks
completed steps; it does not estimate model inference progress.
Set `OPENROUTER_API_KEY` on the base station before starting the services.
Startup, analysis steps, snapshot failures and completion/error messages appear in:

```sh
docker compose -f base_station/compose.yaml logs -f analysis
```

## AI Frame Rate

Set `AI_FPS` in `drone/compose.yaml` (default: 4). It controls how many frames per
second the camera pipeline sends to image recognition. Alternatively, override it
when starting the containers:

```sh
AI_FPS=4 docker compose -f drone/compose.yaml up --build -d
```

Use a positive integer no greater than `VIDEO_FPS` (default: 30). Sampling follows
the requested rate on average, even when `VIDEO_FPS` is not divisible by `AI_FPS`.
Actual detection throughput depends on inference speed; slow consumers can drop
frames.

## Heat Source Overlay

The live interface on port 8080 displays persons and orange thermal bounding boxes
with the maximum temperature. Thermal detections are already included in the AI
result JSON as `thermal.heat_sources`; the result receiver stores and broadcasts
the complete record. Each source's `bbox` contains `x`, `y`, `width` and `height`
in sensor pixels. The interface scales them using `thermal.width` and
`thermal.height`. This is an approximate overlay: accurate alignment with the RGB
video requires camera calibration for differences in field of view and position.
Missing or invalid thermal readings display “–”, while valid readings without
heat sources display zero. The bounding-box toggle controls both types of boxes.
