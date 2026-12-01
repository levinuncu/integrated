"""Check both runtime entry points without a camera or downloaded model weights.

Run with: python -m unittest discover -s tests -v
"""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pi"))

import main as runtime
import webcam_demo
from detector import DetectionResult
from frame_wire import FrameMessage, RgbFrame, TOPIC
from record_buffer import RecordBuffer
from yolo_onnx import FrameDetections


def detection_result():
    return DetectionResult(
        FrameDetections(
            {0: "person"}, (64, 64),
            np.array([[8, 8, 56, 56, .9, 0]], dtype=np.float32),
            np.array([7]),
        ),
        FrameDetections(
            {0: "fire", 1: "smoke"}, (64, 64),
            np.array([[0, 0, 20, 20, .8, 0], [20, 20, 40, 40, .7, 1]], dtype=np.float32),
        ),
    )


def frame_message():
    image = np.full((64, 64, 3), [10, 20, 30], dtype=np.uint8)
    return FrameMessage(RgbFrame("rgb", 42, 100, 64, 64, image.tobytes()), None, None)


def wire_message():
    frame = frame_message()
    metadata = {
        "version": 1,
        "rgb": {
            "camera_id": "rgb", "frame_id": frame.rgb.frame_id,
            "timestamp_ns": frame.rgb.timestamp_ns,
            "width": 64, "height": 64, "format": "RGB888",
        },
        "thermal": None, "time_difference_ns": None,
    }
    return [TOPIC, json.dumps(metadata).encode(), frame.rgb.data, b""]


class EntryPointTests(unittest.TestCase):
    def assert_detections(self, record):
        self.assertEqual(record["schema_version"], 2)
        self.assertEqual(record["frame_id"], 42)
        self.assertEqual(record["person_count"], 1)
        self.assertEqual(record["persons"][0]["id"], 7)
        self.assertTrue(record["fire_detected"])
        self.assertTrue(record["smoke_detected"])
        self.assertEqual(len(record["fire_detections"]), 1)
        self.assertEqual(len(record["smoke_detections"]), 1)
        self.assertGreater(record["timestamp_ns"], 0)
        self.assertEqual((record["image_width"], record["image_height"]), (64, 64))

    def test_main_receives_and_persists_records_for_sender(self):
        for no_posture in (False, True):
            with self.subTest(no_posture=no_posture), tempfile.TemporaryDirectory() as temporary:
                subscriber = Mock()
                subscriber.recv_multipart.side_effect = [
                    [TOPIC, b"invalid", b"", b""], wire_message(), KeyboardInterrupt,
                ]
                detector = Mock()
                detector.detect.return_value = detection_result()
                classifier = Mock()

                def apply_posture(image, record):
                    record["persons"][0]["posture"] = "standing"

                classifier.apply.side_effect = apply_posture
                argv = ["main.py", "--output-dir", temporary, "--confidence", "0.6",
                        "--fire-confidence", "0.7"]
                if no_posture:
                    argv.append("--no-posture")
                with (patch.object(sys, "argv", argv),
                      patch.dict(os.environ, {"RESULT_RECEIVER_HOST": "base-station",
                                              "RESULT_RECEIVER_PORT": "5556"}),
                      patch.object(runtime.signal, "signal"),
                      patch.object(runtime, "create_subscriber", return_value=subscriber),
                      patch.object(runtime, "Detector", return_value=detector) as factory,
                      patch.object(runtime, "ImagePostureClassifier", return_value=classifier) as posture,
                      patch.object(runtime, "ResultSender") as sender):
                    with self.assertRaises(KeyboardInterrupt):
                        runtime.main()
                    factory.assert_called_once_with(person_confidence=.6, fire_confidence=.7)
                    self.assertEqual(posture.call_count, 0 if no_posture else 1)
                    sender.return_value.start.assert_called_once()
                    sender.return_value.close.assert_called_once()
                    self.assertEqual(sender.call_args.kwargs["address"], "tcp://base-station:5556")
                    records = sender.call_args.kwargs["records"].snapshot()
                subscriber.close.assert_called_once_with(linger=0)
                saved = json.loads((Path(temporary) / "records.jsonl").read_text())
                self.assertEqual(records, [saved])
                self.assert_detections(saved)
                self.assertEqual(len(saved["record_id"]), 32)
                self.assertEqual(saved["persons"][0]["posture"], None if no_posture else "standing")
                if no_posture:
                    self.assertIsNone(saved["posture_inference_ms"])
                np.testing.assert_array_equal(detector.detect.call_args.args[0][0, 0], [30, 20, 10])

    def test_webcam_preview_and_local_recording(self):
        for no_posture in (False, True):
            with self.subTest(no_posture=no_posture), tempfile.TemporaryDirectory() as temporary:
                detector = Mock()
                detector.detect.return_value = detection_result()
                camera = Mock()
                camera.capture.return_value = frame_message()
                argv = ["webcam_demo.py"] + (["--no-posture"] if no_posture else [])
                with (patch.object(sys, "argv", argv),
                      patch.object(webcam_demo, "Detector", return_value=detector),
                      patch("image_posture.ImagePostureClassifier") as webcam_posture,
                      patch.object(webcam_demo, "MockCamera", return_value=camera),
                      patch.object(webcam_demo, "RecordBuffer",
                                   side_effect=lambda *a, **k: RecordBuffer(Path(temporary), 600)),
                      patch.object(webcam_demo.cv2, "namedWindow"),
                      patch.object(webcam_demo.cv2, "imshow") as display,
                      patch.object(webcam_demo.cv2, "waitKey", return_value=ord("q")),
                      patch.object(webcam_demo.cv2, "destroyAllWindows")):
                    webcam_demo.main()
                    self.assertEqual(webcam_posture.call_count, 0 if no_posture else 1)
                    display.assert_called_once()
                camera.close.assert_called_once()
                saved = json.loads((Path(temporary) / "records.jsonl").read_text())
                self.assert_detections(saved)
                np.testing.assert_array_equal(detector.detect.call_args.args[0][0, 0], [30, 20, 10])


if __name__ == "__main__":
    unittest.main()
