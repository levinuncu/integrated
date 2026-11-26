"""YOLO preprocessing and decoding for direct ONNX Runtime inference."""

from ast import literal_eval
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from onnx_model import create_session


@dataclass
class FrameDetections:
    names: dict[int, str]
    orig_shape: tuple[int, int]
    boxes: np.ndarray  # N x 6: xyxy, confidence, class index
    track_ids: np.ndarray | None = None


def prepare_image(image: np.ndarray, shape: tuple[int, int], *, stride: int = 32, dynamic: bool = False):
    """Centered letterbox, BGR -> RGB, and float32 NCHW in [0, 1]."""
    height, width = image.shape[:2]
    gain = min(shape[0] / height, shape[1] / width)
    resized = (max(1, round(width * gain)), max(1, round(height * gain)))
    dw, dh = shape[1] - resized[0], shape[0] - resized[1]
    if dynamic:
        dw, dh = dw % stride, dh % stride
    left, right = round(dw / 2 - .1), round(dw / 2 + .1)
    top, bottom = round(dh / 2 - .1), round(dh / 2 + .1)
    if resized != (width, height):
        image = cv2.resize(image, resized, interpolation=cv2.INTER_LINEAR)
    image = cv2.copyMakeBorder(image, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    tensor = np.ascontiguousarray(image[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32)
    tensor /= 255.0
    return tensor, gain, (left, top)


class YoloModel:
    def __init__(self, path: Path, confidence: float, categories: set[str]) -> None:
        if not 0 < confidence <= 1:
            raise ValueError("confidence must be greater than 0 and at most 1")
        self.session = create_session(path)
        metadata = self.session.get_modelmeta().custom_metadata_map
        self.names = {int(key): str(value) for key, value in literal_eval(metadata["names"]).items()}
        if not categories.issubset(self.names.values()):
            raise ValueError(f"{path.name} must contain {sorted(categories)}")
        self.classes = [key for key, value in self.names.items() if value in categories]
        self.confidence = confidence
        fallback = "end2end" if metadata.get("end2end", "False").lower() == "true" else "raw"
        self.output_format = metadata.get("drone_output_format", fallback)
        if self.output_format not in ("raw", "end2end"):
            raise ValueError(f"Unsupported YOLO output format: {self.output_format}")
        self.input = self.session.get_inputs()[0]
        self.dynamic = not all(isinstance(value, int) for value in self.input.shape[2:])
        self.image_shape = tuple(literal_eval(metadata["imgsz"])) if self.dynamic else tuple(self.input.shape[2:])
        self.stride = int(metadata.get("stride", 32))

    def predict(self, frame: np.ndarray) -> FrameDetections:
        tensor, gain, padding = prepare_image(frame, self.image_shape, stride=self.stride, dynamic=self.dynamic)
        output = self.session.run(None, {self.input.name: tensor})[0]
        if output.ndim != 3 or output.shape[0] != 1:
            raise ValueError(f"Expected single-image YOLO output, got {output.shape}")
        predictions = output[0]
        if self.output_format == "end2end":
            if predictions.shape[1] != 6:
                raise ValueError(f"Unexpected end-to-end YOLO output: {output.shape}")
            rows = predictions.copy()
        else:
            predictions = predictions.T
            if predictions.shape[1] != 4 + len(self.names):
                raise ValueError(f"Unexpected raw YOLO output: {output.shape}")
            scores = predictions[:, 4:]
            classes = scores.argmax(axis=1)
            xywh = predictions[:, :4]
            rows = np.empty((len(predictions), 6), dtype=np.float32)
            rows[:, :2] = xywh[:, :2] - xywh[:, 2:] / 2
            rows[:, 2:4] = xywh[:, :2] + xywh[:, 2:] / 2
            rows[:, 4] = scores[np.arange(len(scores)), classes]
            rows[:, 5] = classes

        keep = np.isfinite(rows).all(axis=1) & (rows[:, 4] > self.confidence) & np.isin(rows[:, 5], self.classes)
        rows = rows[keep]
        if self.output_format == "raw" and len(rows):
            selected = []
            for category in self.classes:
                indices = np.flatnonzero(rows[:, 5] == category)
                boxes = rows[indices, :4].copy()
                boxes[:, 2:] -= boxes[:, :2]
                local = cv2.dnn.NMSBoxes(boxes.tolist(), rows[indices, 4].tolist(), self.confidence, .7)
                selected.extend(indices[np.asarray(local, dtype=int).ravel()])
            selected = sorted(selected, key=lambda index: rows[index, 4], reverse=True)[:300]
            rows = rows[selected]

        height, width = frame.shape[:2]
        rows[:, [0, 2]] = np.clip((rows[:, [0, 2]] - padding[0]) / gain, 0, width)
        rows[:, [1, 3]] = np.clip((rows[:, [1, 3]] - padding[1]) / gain, 0, height)
        rows = rows[(rows[:, 2] > rows[:, 0]) & (rows[:, 3] > rows[:, 1])]
        return FrameDetections(self.names, (height, width), rows)
