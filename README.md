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

## Navigation

The **Missionen** page renders the room and beacons reported by the navigation
program. Select a pin on the map or enter X and Y, then enter the target height
Z in metres. After the program reports arrival, the return button sends the
mission ID. When it reports `home`, the page is ready for the next target.

On the base station, set distinct `MISSION_OPERATOR_TOKEN` and
`MISSION_LINK_TOKEN` values and set `MISSION_CONTROL_BIND` to the address
reachable from the Pi. The default published port is `8011`.

```sh
docker compose -f base_station/compose.yaml --profile navigation up --build -d
docker compose -f base_station/compose.yaml exec web-interface nginx -s reload
```

On the Pi, use the same `MISSION_LINK_TOKEN` and set `MISSION_CONTROL_URL` to
the base station address, including the port. Run Simay's program with its Unix
socket in `/run/integrated-sensors/navigation.sock`. With a different host
directory or socket name, set `NAVIGATION_SOCKET_DIR` or
`NAVIGATION_SOCKET_NAME` before starting the bridge.

```sh
docker compose -f drone/compose.yaml up --build -d mission-bridge
```

Open `http://<base-station-ip>:8080/missions` and enter the operator token.
The link uses HTTP on the local test network. The browser uses the operator
token and the drone bridge uses the separate link token.

See the [local socket protocol](docs/simay-navigation-protocol.md) for the
room, command and status formats. After a socket reconnect, the bridge
requests the current status before accepting commands. An unconfirmed start
is never replayed automatically.

## Mission Communication Demo

The base station holds one mission at a time. The drone polls the base station
for commands and reports simulated progress. The two demo services can run
without cameras or flight hardware. Set the same `MISSION_DEMO_TOKEN` on both
machines and set `BASE_STATION_IP` to the base station's test-network address.

```sh
# On the base station, bind to its address on the test network.
MISSION_DEMO_BIND="$BASE_STATION_IP" docker compose -f base_station/compose.yaml up --build mission-demo

# On the drone, point to that same base station address.
MISSION_DEMO_URL="http://${BASE_STATION_IP}:8010" docker compose -f drone/compose.yaml up --build mission-demo
```

The host port defaults to `8010` and is configurable on the base station via
`MISSION_DEMO_PORT`. It binds to loopback by default. Use the HTTP demo on the
test network.

From a terminal on the base station, set `MISSION_DEMO_URL` to the same URL
used by the drone and run:

```sh
mission_id=$(uuidgen)
curl -fsS -H "Authorization: Bearer ${MISSION_DEMO_TOKEN}" \
  -H 'Content-Type: application/json' \
  -d "{\"mission_id\":\"${mission_id}\",\"goal\":{\"map_id\":\"test-room\",\"x\":1.5,\"y\":2.0}}" \
  "${MISSION_DEMO_URL}/mission/start"

curl -fsS -H "Authorization: Bearer ${MISSION_DEMO_TOKEN}" "${MISSION_DEMO_URL}/mission"

# When GET /mission shows "arrived", request the return.
curl -fsS -H "Authorization: Bearer ${MISSION_DEMO_TOKEN}" \
  -H 'Content-Type: application/json' -d "{\"mission_id\":\"${mission_id}\"}" \
  "${MISSION_DEMO_URL}/mission/return"
```

The command states are `start_requested` and `return_requested`. The drone
reports `started`, `arrived`, `returning`, and `home` to
`POST /mission/events`, with the same mission ID. The corresponding status
after `started` is `flying`. A return request before `arrived` gets HTTP 409.
Use the same mission ID for retries and a fresh ID for a new mission. The demo
keeps its state in memory until the base station service restarts.

The demo transports a map ID and 2D coordinates for the outbound goal. Simay's
pathfinding program will remember the drone's position at the start of the
mission. Return uses that position and carries only the mission ID.
The [local navigation protocol proposal](docs/simay-navigation-protocol.md)
describes the planned interface for 3D room and beacon data and the mission
messages exchanged with Simay's program on the Pi.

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
