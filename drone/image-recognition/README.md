# Image Recognition Progress Plan

## Overview

```mermaid
flowchart TD
    A["Camera Frames"]
    T["Thermal Frames"]

    subgraph Models["Models"]
        B["Person Detection<br/>YOLO26n COCO model"]
        C["Fire Detection<br/>YOLO26n trained model"]
        D["Pose Estimation<br/>MobileCLIP posture"]
    end

    A --> B
    A --> C
    A --> D
    T --> E["Heat Source Detection"]

    B --> F["ONNX Runtime"]
    C --> F
    D --> F

    F --> G["Records"]
    E --> G

    G --> H["Store Locally"]
    G --> I["Send to Base Station"]
    I --> J["Display"]
    I --> K["Store"]
```

## V7 - Thermal Heat Source Detection

The drone detects warm regions on the native 32 × 24 grid and includes them in its detection records. The PC demo shows a heatmap with boxes and temperatures. The drone currently uses `FakeThermalCamera` at 8 Hz by default. The physical MLX90640 adapter is set to 2 Hz.

### Commands

**Set up the PC**

From `drone/image-recognition`, create the environment once. The PC commands below use this environment.

```powershell
python -m venv .venv-onnx                       # Create the environment
.\.venv-onnx\Scripts\Activate.ps1               # Activate it in PowerShell
python -m pip install -r pi/requirements.txt   # Install from the requirements file
```

**Try the heat-source demo**

```sh
python pi/heat_source_demo.py

# Run any variant on its own
python pi/heat_source_demo.py --fps 2                         # Replay 2 frames per second
# --no-hotspots skips added hotspots
# --heat-delta-c sets the required difference above the frame median in °C
python pi/heat_source_demo.py --no-hotspots --heat-delta-c 1.5
python pi/heat_source_demo.py --heat-absolute-c 55            # Absolute threshold in °C
python pi/heat_source_demo.py --heat-min-area 3               # Minimum region size in pixels
python pi/heat_source_demo.py --heat-very-hot-c 80             # Keep smaller regions if they reach 80 °C
python pi/heat_source_demo.py --help                          # Show all options
```

The demo loads recorded temperatures from `drone/data/thermal/frames.csv` when present. Compose uses the real thermal camera over I²C. To prepare more demo recordings, use the [dataset converter](pc/prepare_thermal_frames.py).

**Try the RGB webcam demo**

```sh
python pi/webcam_demo.py

# --camera selects the webcam index, --interval sets seconds between analyses
python pi/webcam_demo.py --camera 1 --interval 0.5
# --person-confidence and --fire-confidence set separate detection thresholds
python pi/webcam_demo.py --person-confidence 0.6 --fire-confidence 0.7
python pi/webcam_demo.py --no-posture  # Skip posture classification
python pi/webcam_demo.py --help        # Show all options
```

### How it works

```mermaid
flowchart LR
    A["Recorded temperatures or synthetic background"] --> B["FakeThermalCamera<br/>Adds zero, one or several synthetic hotspots"]
    B --> C["Find pixels above median + 5 °C<br/>or at least 55 °C"]
    C --> D["Group neighboring pixels, including diagonals<br/>Keep ≥3 pixels or a peak ≥80 °C"]
    D --> E["Frame stats and per-region boxes, areas and temperatures"]
```

The thresholds and synthetic hotspots are test values.

**Dataset citation.** Haa-mim, S. M., Uddin, M. R., Rouf, A., Yasin, A., and Hasan, R. (2026). *A Dual-Head Convolutional Network for Joint Human Presence, Posture and Bounding-Box Estimation from Ultra-Low-Resolution Thermal Images*. SoCTA, Lecture Notes in Networks and Systems, Springer. [MLX90640 Thermal IR Dataset](https://github.com/abbasyasin1n2/mlx90640-thermal-ir-dataset#citation)

## V6 - ONNX Models in Git

A fresh checkout includes `yolo26n.onnx`, `fire_smoke.onnx` and
`posture.onnx` in `models/`. The Docker build copies them into `/app/models`,
replacing the Compose bind mount configured through `IMR_MODELS_DIR`. For initial
setup, use the checked-in models directly. Use the PC export below to regenerate
them after training or changing the posture viewpoint.

## V5 - ONNX Runtime

All three models run with ONNX Runtime on CPU; ByteTrack uses NumPy/LAP.
PyTorch, Ultralytics and OpenCLIP are only needed for PC preparation/training.
Commands below run from `drone/image-recognition`.

**PC export (existing trained weights, no retraining):**

```powershell
.\.venv\Scripts\python.exe -m pip install -r pc/requirements.txt
.\.venv\Scripts\python.exe pc/export_onnx.py
```

Copy `yolo26n.onnx`, `fire_smoke.onnx` and `posture.onnx` from `models/` to the Pi.
Keep the `.pt` files on the PC for training and future exports.
Rerun the export after training or changing the posture viewpoint.

**Pi setup and start (fresh environment):**

```bash
python3 -m venv .venv-onnx
source .venv-onnx/bin/activate
python -m pip install -r pi/requirements.txt
python pi/webcam_demo.py --person-confidence 0.5 --fire-confidence 0.5
```

Windows test: `.\.venv-onnx\Scripts\python.exe pi/webcam_demo.py`.
Other options remain `--camera`, `--interval` and `--no-posture`.
Records and preview keep the same format. Training on the PC can still use CUDA.

**Camera pipeline and base station:**

`pi/main.py` runs the same ONNX person tracking, posture and fire/smoke models as
`pi/webcam_demo.py`. It receives camera frames over ZeroMQ, keeps a local JSONL
ring buffer and sends records to the base station with acknowledgements and retries.
The webcam demo remains a standalone preview with local recording.

Docker mounts the same exported models from `drone/image-recognition/models/`
read-only at `/app/models`. To use another directory, set `IMR_MODELS_DIR`
(for example `./data/models`, relative to `drone/`). Run these commands from the repository root:

```bash
# -f selects the Compose file, --build builds images, -d runs in the background
docker compose -f base_station/compose.yaml up --build -d
docker compose -f drone/compose.yaml up --build -d
```

When the base station runs on a separate computer, set `RESULT_RECEIVER_HOST` and
`VIDEO_RECEIVER_HOST` to its IP address before starting the drone services.
Open `http://<base-station-ip>:8080` for the live video and person overlays.

For a local test without Docker, keep the exported models in
`drone/image-recognition/models/` and run from `drone/image-recognition`:

```bash
# --address points to the ZeroMQ publisher
# The confidence flags set separate thresholds for people and fire/smoke
python pi/main.py --address tcp://localhost:5555 --person-confidence 0.5 --fire-confidence 0.5
python pi/main.py --help  # Show all options, including thermal thresholds and record settings
```

Set `RESULT_RECEIVER_HOST=localhost` when the result receiver runs on the same PC.
`--no-posture` works with both entry points. Main also accepts `--confidence` as an
alias for `--person-confidence`, plus `--keep-records`, `--output-dir` and
`--posture-margin`. Model preparation/downloads run on the PC using `pc/prepare_models.py`
and `pc/export_onnx.py`; the Pi runtime loads the exported models offline.
Older PyTorch options (`--pose`, `--track`, `--threads`, `--download-models`) do not
apply to this runtime: person tracking is always enabled and ONNX uses three CPU threads.

Run the entry point regression checks from `drone/image-recognition` with
`python -m unittest discover -s tests -v`. They use test frames and model outputs,
so no webcam or model weights are required.

## V4 - New Fire Detection Model

Person tracking, MobileCLIP posture and a separate YOLO26n fire/smoke model.
Pi models: `yolo26n.pt`, `posture.pt`, `fire_smoke.pt` in `models/`.
Run all commands from `drone/image-recognition` in your Python environment.

**PC setup (internet required):**

```bash
python -m pip install -r pc/requirements.txt
python pc/prepare_models.py --viewpoint drone
python pc/train_fire.py
```
Use `--viewpoint generic` for webcam descriptions. Copy all three model files to the Pi.
Fire training: up to 35 epochs, GPU if available, train/val only; test stays held out.
Best weights are copied to `models/fire_smoke.pt`; logs stay in `runs/fire/`.
The preview loads the new weights automatically on its next start.

**Pi / webcam test:**

```bash
python -m pip install -r pi/requirements.txt
python pi/webcam_demo.py
```
Options: `--camera 1`, `--person-confidence 0.7`, `--fire-confidence 0.6`, `--interval 0.1`, `--no-posture`.
Defaults: one analysis per second, last 600 records in `drone/data/imr_records/`.
Person and fire/smoke confidence thresholds are independent; both default to `0.5`.
Without `fire_smoke.pt`, person tracking still runs; fire/smoke flags are `null` and the preview shows `n/a`.
The current `pi/main.py` is the ONNX ZeroMQ receiver described in V5 above.

## V3 - Person, Fire and Smoke Detection

### Basic Structure

- `prepare_fire.py` adds COCO person boxes to Home-fire images. Classes: `0=person`, `1=smoke`, `2=fire`.
- `webcam_demo.py --fire` uses `models/homefire_best.pt` to detect all three classes with one YOLO model. MobileCLIP still classifies each person's posture.
- The preview and JSON records include fire/smoke boxes, confidence scores and detection flags.

### Dataset and Results

Short D-Fire/VisDrone trials gave weak results. We chose [Home-fire](https://github.com/PengBo0/Home-fire-dataset) for its indoor scenes and fine-tuned the original COCO `yolo26n.pt`.

- 3,900 training images, 1,300 validation images; 1,300 test images held back from training.
- 35 epochs in about 8 hours on the GTX 1050, image size 640, batch size 1.
- Best model: validation mAP50 **0.8284**, mAP50-95 **0.5426**, averaged over all three classes.

Person labels were added with the COCO base model. These are validation scores; performance on drone footage still needs testing. Details are in `fire_prototype_summary.json`.

### Setup and Usage

Run from `drone/image-recognition` with `models/homefire_best.pt` and `models/posture.pt` available:

```powershell
.\.venv\Scripts\python.exe webcam_demo.py --fire --confidence 0.7 --interval 0.1
```

- `--confidence` filters all three classes; the demo default is `0.5`.
- Add `--track` for person IDs. `--fire` cannot be combined with `--pose` (joint keypoints).

## V2

### Webcam Demo as Mock Main

`webcam_demo.py` is the current baseline. Its `MockCamera` wraps the webcam and returns the same `FrameMessage`/`RgbFrame` format as the camera pipeline, with frame IDs and monotonic capture timestamps. Thermal data is absent. The demo converts the RGB bytes back to a BGR image for the existing detector.

The demo reads webcam frames continuously and analyzes the newest frame at the configured interval. The preview shows the last analyzed frame. `RecordBuffer` keeps only the last N measurements in `drone/data/imr_records/records.jsonl` and restores them on restart. Measurements without detections are saved too.

```powershell
python webcam_demo.py --interval 1 --keep-records 600
```

- `--interval`: Minimum seconds between inference starts; default is 1.
- `--keep-records`: Maximum number of saved measurements; default is 600.
- `--output-dir`: Ring buffer directory; defaults to `drone/data/imr_records` relative to the repository.
- The existing `--camera`, `--confidence`, `--pose`, `--track` and `--download-models` options remain available.

### Image-Based Posture Estimation

`image_posture.py` uses pretrained [MobileCLIP2-S0](https://huggingface.co/timm/MobileCLIP2-S0-OpenCLIP) to compare each YOLO person crop with text descriptions of standing, lying, sitting, crouching and unclear posture. `--pose` is optional; classification uses the image crop. The preview shows the posture, optional tracking ID and person detection confidence (`det`) directly on each person's box. Uncertain postures appear as `unknown`. Image/text similarities remain in the JSON records; they are not shown in a side panel.

`prepare_posture.py` downloads the full model on a PC, encodes three text descriptions per class and exports the image encoder with the averaged text features to `models/posture.pt` (about 45.5 MB). Run the export again after changing the descriptions.

Run from `drone/image-recognition` using the existing `.venv`:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-posture.txt
.\.venv\Scripts\python.exe webcam_demo.py --download-models
.\.venv\Scripts\python.exe prepare_posture.py
.\.venv\Scripts\python.exe webcam_demo.py --track
```

For drone footage, export descriptions covering overhead and oblique views from above:

```powershell
.\.venv\Scripts\python.exe prepare_posture.py --viewpoint drone
```

This overwrites `models/posture.pt` with the selected text prototypes. The default `--viewpoint generic` restores the original descriptions for webcam tests. Prompt changes require re-exporting the model. This changes the text comparisons, without training the image encoder or changing YOLO keypoint detection. Drone prompts have to be tested, once the camera and ai branch is merged.

- `--posture-margin`: Minimum gap between the two highest similarities; default is `0.01`.
- `--threads`: PyTorch CPU threads; default is `3`.
- Posture remains `null` if the unclear-posture class wins, the best similarity is below `0.15`, or the gap is below `--posture-margin`.

Model preparation needs internet. Normal model loading and inference run offline; missing weights cause an error. On the Pi 5, install `requirements.txt` and copy `models/yolo26n.pt` and `models/posture.pt` from the PC. Also copy `models/yolo26n-pose.pt` if using `--pose`. OpenCLIP is only needed for preparation. Person crops are processed one at a time to limit memory use.

The posture classifier still needs validation on drone footage.

### JSON Format, Version 2

Version 2 includes the posture result and classification details. Stored records omit `fps`; the processing interval is configured separately. The webcam demo still displays measured FPS in its preview.

```json
{
  "schema_version": 2,
  "frame_id": 0,
  "timestamp": "2026-10-31T12:00:00.000+00:00",
  "timestamp_ns": 1793448000000000000,
  "time_ms": 1793448000000,
  "image_width": 640,
  "image_height": 480,
  "person_count": 1,
  "persons": [
    {
      "id": null,
      "confidence": 0.94,
      "bbox_xyxy": [100.0, 50.0, 250.0, 400.0],
      "keypoints": null,
      "posture": "standing",
      "moving": null,
      "moving_confidence": null,
      "posture_classification": {
        "candidate": "standing",
        "similarities": {
          "standing": 0.3,
          "lying": 0.1,
          "sitting": 0.22,
          "crouching": 0.19,
          "unknown": 0.17
        },
        "margin": 0.08,
        "crop_xyxy": [85, 15, 265, 435],
        "min_margin": 0.01,
        "min_similarity": 0.15
      }
    }
  ],
  "fire_detected": null,
  "fire_confidence": null,
  "ir_hotspot": null,
  "posture_inference_ms": 86.6
}
```

- `posture`: `standing`, `lying`, `sitting`, `crouching`, or `null` when unclear.
- `posture_classification`: Candidate, similarities, gap between the two best matches, crop coordinates and thresholds. Similarities are not probabilities.
- `posture_inference_ms`: Total crop processing and posture inference time for the measurement, in milliseconds.
- `moving` and `moving_confidence`: Not implemented yet; both contain `null`.
- `frame_id`: RGB frame ID from the source. `MockCamera` increments it for every captured webcam frame, so IDs may have gaps between analyzed frames.
- `timestamp`, `timestamp_ns`, `time_ms`: UTC/Unix reception time of the selected frame, before inference.
- `image_width`, `image_height`, bounding boxes and keypoints refer to the RGB image received by the detector, including any resizing already done by the camera pipeline.

Thermal heat-source detection and movement analysis are still pending. Raw thermal measurements are not stored in ImR records yet.

- [x] Define the JSON format for ImR records.
- [ ] Agree with the team on how often to capture, analyze, save and send ImR records to the base station.
- [x] Add logic to detect whether a person is standing or lying (Pose Estimator).
- [x] Prepare the datasets and keep training, validation and test data separate.
- [x] Train a model to detect people, fire and smoke with Home-fire.

## V1 - Setup, Basic Structure and Demo

### Basic Structure

- `detector.py` loads YOLO26n and converts the results to values that can be saved as JSON
- `webcam_demo.py` reads webcam frames, displays bounding boxes, confidence scores
and FPS, and saves the results in a preliminary JSON schema

### Setup and Usage

```powershell
python -m venv .venv  # Only needed if the virtual environment does not exist yet.
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe webcam_demo.py --download-models
.\.venv\Scripts\python.exe webcam_demo.py
```

The models `yolo26n.pt` and `yolo26n-pose.pt` are stored in `models/` when calling the webcam demo with `--download-models`

Additional options:

- `--camera`: Choose camera; default is 0
- `--confidence`: Change confidence for recognizing a person
- `--pose`: Enables pose tracking at joints
- `--track`: Enables tracking people beyond time frames

### JSON Format, Version 1

Each run creates `runs/detections_<UTC-time>.jsonl`. Records are different lines in the JSON file. Records without detections are also saved (`person_count: 0`, `persons: []`).

Current (preliminary) JSON entry example:

```json
{
  "schema_version": 1,
  "frame_id": 0,
  "timestamp": "2026-10-31T12:00:00.000+00:00",
  "timestamp_ns": 1793448000000000000,
  "time_ms": 1793448000000,
  "image_width": 640,
  "image_height": 480,
  "fps": 12.5,
  "person_count": 1,
  "persons": [
    {
      "id": null,
      "confidence": 0.94,
      "bbox_xyxy": [100.0, 50.0, 250.0, 400.0],
      "keypoints": null,
      "posture": null,
      "moving": null
    }
  ],
  "fire_detected": null,
  "fire_confidence": null,
  "ir_hotspot": null
}
```

- `frame_id`: The frame number. Starts at 0 each time the demo starts.
- `timestamp`: The time the program received the frame, before detection starts. Written as a readable date and time in UTC. This is not the exact time the camera took the picture.
- `timestamp_ns`: The same time, as nanoseconds since January 1, 1970 (UTC).
- `time_ms`: The same time, as milliseconds since January 1, 1970 (UTC).
- `bbox_xyxy`: The box around a person: `[left, top, right, bottom]`. All values are pixels in the original image. The top-left corner is `(0, 0)`. x increases to the right, and y increases downward.
- `confidence`: The model's score from 0 to 1. Higher values mean more confidence.
- `id`: The person's tracking ID. Only set when `--track` is enabled.
- `keypoints`: With `--pose`, the 17 body points in a fixed order called COCO order. Each point contains `[x, y, confidence]`. x and y are pixels in the original image. Points with low confidence may have coordinates of 0, so check their scores.
- `posture`, `moving`, `fire_detected`, `fire_confidence`, `ir_hotspot`: Not implemented yet, so the fields contain `null`.
