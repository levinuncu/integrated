from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from ultralytics import YOLO
from ultralytics.engine.results import Results


MODEL_DIR = Path(__file__).resolve().parents[1] / "models"


# The Pi only loads prepared weights; downloads belong to pc/prepare_models.py.
def load_model() -> YOLO:
    path = MODEL_DIR / "yolo26n.pt"
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run pc/prepare_models.py on the PC and copy models/ to the Pi.")
    return YOLO(str(path))


class PersonDetector:
    """Person detection with persistent ByteTrack IDs."""

    def __init__(self, confidence: float = 0.5) -> None:
        if not 0 < confidence <= 1:
            raise ValueError("confidence must be greater than 0 and at most 1")
        self.model = load_model()
        names = self.model.names
        if "person" not in names.values():
            raise ValueError("Model must contain the person class")
        self.person_class = next(index for index, name in names.items() if name == "person")
        self.confidence = confidence

    def detect(self, frame: np.ndarray) -> Results:
        """Track people and return coordinates in the original image."""
        return self.model.track(
            frame, persist=True, tracker="bytetrack.yaml", classes=[self.person_class],
            conf=self.confidence, imgsz=640, verbose=False,
        )[0]


def create_record(
    result: Results, frame_id: int, timestamp_ns: int
) -> dict:
    """Convert tensor results to plain Python values for JSON."""
    result = result.cpu()
    persons = []
    if result.boxes is not None:
        for box in result.boxes:
            category = result.names[int(box.cls.item())]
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

    height, width = result.orig_shape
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
        # Keep reserved fields stable for the upcoming fire/smoke and thermal models.
        "fire_detected": None,
        "fire_confidence": None,
        "fire_detections": [],
        "smoke_detected": None,
        "smoke_confidence": None,
        "smoke_detections": [],
        "ir_hotspot": None,
    }
