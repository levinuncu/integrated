"""Person tracking and fire/smoke inference without PyTorch or Ultralytics."""

from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np

from byte_tracker import ByteTracker
from onnx_model import MODEL_DIR
from yolo_onnx import FrameDetections, YoloModel


@dataclass
class DetectionResult:
    person_result: FrameDetections
    fire_result: FrameDetections | None


class Detector:
    def __init__(self, person_confidence: float = .5, fire_confidence: float = .5) -> None:
        for name, value in (("person_confidence", person_confidence), ("fire_confidence", fire_confidence)):
            if not 0 < value <= 1:
                raise ValueError(f"{name} must be greater than 0 and at most 1")
        self.model = YoloModel(MODEL_DIR / "yolo26n.onnx", person_confidence, {"person"})
        self.tracker = ByteTracker()
        self.fire_model = None
        if (MODEL_DIR / "fire_smoke.onnx").is_file():
            self.fire_model = YoloModel(MODEL_DIR / "fire_smoke.onnx", fire_confidence, {"fire", "smoke"})
            if len(self.fire_model.names) != 2:
                raise ValueError("fire_smoke.onnx must contain only fire and smoke classes")
        else:
            print("Fire/smoke model not installed. Run pc/export_onnx.py and copy fire_smoke.onnx to models/.", flush=True)

    def detect(self, frame: np.ndarray) -> DetectionResult:
        persons = self.model.predict(frame)
        tracks = self.tracker.update(persons.boxes)
        if len(tracks) or self.tracker.has_unconfirmed:
            persons.boxes = tracks[:, [0, 1, 2, 3, 5, 6]]
            persons.track_ids = tracks[:, 4].astype(int)
            height, width = persons.orig_shape
            persons.boxes[:, [0, 2]] = np.clip(persons.boxes[:, [0, 2]], 0, width)
            persons.boxes[:, [1, 3]] = np.clip(persons.boxes[:, [1, 3]], 0, height)
        hazards = self.fire_model.predict(frame) if self.fire_model is not None else None
        return DetectionResult(persons, hazards)


def create_record(result: DetectionResult, frame_id: int, timestamp_ns: int) -> dict:
    people = result.person_result
    persons = []
    for index, box in enumerate(people.boxes):
        if people.names[int(box[5])] != "person":
            continue
        persons.append({
            "id": int(people.track_ids[index]) if people.track_ids is not None else None,
            "confidence": round(float(box[4]), 4),
            "bbox_xyxy": [round(float(value), 2) for value in box[:4]],
            "keypoints": None,
            "posture": None,
            "moving": None,
            "moving_confidence": None,
        })
    fire_detections, smoke_detections = [], []
    hazards = result.fire_result
    if hazards is not None:
        if hazards.orig_shape != people.orig_shape:
            raise ValueError("Person and fire results must refer to the same image")
        for box in hazards.boxes:
            category = hazards.names[int(box[5])]
            if category not in ("fire", "smoke"):
                continue
            detections = fire_detections if category == "fire" else smoke_detections
            detections.append({
                "confidence": round(float(box[4]), 4),
                "bbox_xyxy": [round(float(value), 2) for value in box[:4]],
            })
    height, width = people.orig_shape
    return {
        "schema_version": 2,
        "frame_id": frame_id,
        "timestamp": datetime.fromtimestamp(timestamp_ns / 1_000_000_000, timezone.utc).isoformat(timespec="milliseconds"),
        "timestamp_ns": timestamp_ns,
        "time_ms": timestamp_ns // 1_000_000,
        "image_width": width,
        "image_height": height,
        "person_count": len(persons),
        "persons": persons,
        "fire_detected": bool(fire_detections) if hazards is not None else None,
        "fire_confidence": max((item["confidence"] for item in fire_detections), default=None),
        "fire_detections": fire_detections,
        "smoke_detected": bool(smoke_detections) if hazards is not None else None,
        "smoke_confidence": max((item["confidence"] for item in smoke_detections), default=None),
        "smoke_detections": smoke_detections,
        "ir_hotspot": None,
    }
