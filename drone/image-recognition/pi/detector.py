from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from ultralytics import YOLO
from ultralytics.engine.results import Results


MODEL_DIR = Path(__file__).resolve().parents[1] / "models"


# The Pi only loads prepared weights; downloads belong to pc/prepare_models.py.
def load_model(name: str = "yolo26n.pt") -> YOLO:
    path = MODEL_DIR / name
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run pc/prepare_models.py on the PC and copy models/ to the Pi.")
    return YOLO(str(path))


@dataclass
class DetectionResult:
    person_result: Results
    fire_result: Results | None


class Detector:
    """Independent person tracking and fire/smoke detection on the same frame."""

    def __init__(self, person_confidence: float = 0.5, fire_confidence: float = 0.5) -> None:
        for name, value in (("person_confidence", person_confidence), ("fire_confidence", fire_confidence)):
            if not 0 < value <= 1:
                raise ValueError(f"{name} must be greater than 0 and at most 1")
        self.model = load_model()
        names = self.model.names
        if "person" not in names.values():
            raise ValueError("Model must contain the person class")
        self.person_class = next(index for index, name in names.items() if name == "person")
        self.person_confidence = person_confidence
        self.fire_confidence = fire_confidence
        self.fire_model = None
        if (MODEL_DIR / "fire_smoke.pt").is_file():
            self.fire_model = load_model("fire_smoke.pt")
            if len(self.fire_model.names) != 2 or set(self.fire_model.names.values()) != {"fire", "smoke"}:
                raise ValueError("fire_smoke.pt must contain only fire and smoke classes")
        else:
            print("Fire/smoke model not installed. Run pc/train_fire.py and copy models/fire_smoke.pt to the Pi.", flush=True)

    def detect(self, frame: np.ndarray) -> DetectionResult:
        """Return both models' results in original-image coordinates."""
        persons = self.model.track(
            frame, persist=True, tracker="bytetrack.yaml", classes=[self.person_class],
            conf=self.person_confidence, imgsz=640, verbose=False,
        )[0]
        hazards = None
        if self.fire_model is not None:
            hazards = self.fire_model.predict(
                frame, conf=self.fire_confidence, imgsz=640, verbose=False,
            )[0]
        return DetectionResult(persons, hazards)


def create_record(
    result: DetectionResult, frame_id: int, timestamp_ns: int
) -> dict:
    """Convert tensor results to plain Python values for JSON."""
    persons_result = result.person_result.cpu()
    persons = []
    if persons_result.boxes is not None:
        for box in persons_result.boxes:
            category = persons_result.names[int(box.cls.item())]
            if category != "person":
                continue

            persons.append(
                {
                    "id": int(box.id.item()) if box.id is not None else None,
                    "confidence": round(float(box.conf.item()), 4),
                    "bbox_xyxy": [round(float(x), 2) for x in box.xyxy[0].tolist()],
                    "keypoints": None,  # Retained for compatibility with existing records.
                    "posture": None,
                    "moving": None,
                    "moving_confidence": None,
                }
            )

    fire_detections, smoke_detections = [], []
    if result.fire_result is not None:
        hazards = result.fire_result.cpu()
        if hazards.orig_shape != persons_result.orig_shape:
            raise ValueError("Person and fire results must refer to the same image")
        if hazards.boxes is not None:
            for box in hazards.boxes:
                category = hazards.names[int(box.cls.item())]
                if category not in ("fire", "smoke"):
                    continue
                detections = fire_detections if category == "fire" else smoke_detections
                detections.append({
                    "confidence": round(float(box.conf.item()), 4),
                    "bbox_xyxy": [round(float(value), 2) for value in box.xyxy[0].tolist()],
                })
    height, width = persons_result.orig_shape
    timestamp = datetime.fromtimestamp(timestamp_ns / 1_000_000_000, timezone.utc)
    return {
        "schema_version": 2,
        "frame_id": frame_id,
        "timestamp": timestamp.isoformat(timespec="milliseconds"),
        "timestamp_ns": timestamp_ns,
        "time_ms": timestamp_ns // 1_000_000,
        "image_width": width,
        "image_height": height,
        "person_count": len(persons),
        "persons": persons,
        "fire_detected": bool(fire_detections) if result.fire_result is not None else None,
        "fire_confidence": max((item["confidence"] for item in fire_detections), default=None),
        "fire_detections": fire_detections,
        "smoke_detected": bool(smoke_detections) if result.fire_result is not None else None,
        "smoke_confidence": max((item["confidence"] for item in smoke_detections), default=None),
        "smoke_detections": smoke_detections,
        "ir_hotspot": None,
    }
