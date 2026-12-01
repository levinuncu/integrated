
"""Run person detection on RGB frames received via ZeroMQ."""

import argparse
import os
import signal
import subprocess
import sys
from math import isfinite
from pathlib import Path
from threading import Event
from time import perf_counter, time_ns

import cv2
import numpy as np
import torch
import zmq

from uuid import uuid4

from result_sender import ResultSender

from detector import PersonDetector, create_record, load_model
from frame_wire import TOPIC, FrameMessage, decode_message
from image_posture import ImagePostureClassifier
from record_buffer import RecordBuffer

from detector import MODEL_DIR, PersonDetector, create_record, load_model
from image_posture import MODEL_PATH, ImagePostureClassifier

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--address",
        default=os.getenv(
            "CAMERA_FRAMES_ADDRESS",
            "tcp://camera-pipeline:5555",
        ),
        help="ZeroMQ address of the camera pipeline",
    )
    parser.add_argument("--confidence", type=float, default=0.5)
    parser.add_argument("--keep-records", type=int, default=600)
    parser.add_argument("--pose", action="store_true")
    parser.add_argument("--track", action="store_true")
    parser.add_argument("--posture-margin", type=float, default=0.01)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data" / "imr_records",
    )
    parser.add_argument("--download-models", action="store_true")

    args = parser.parse_args()

    if not 0 < args.confidence <= 1:
        parser.error("--confidence must be in (0, 1)")
    if args.keep_records <= 0:
        parser.error("--keep-records must be positive")
    if not isfinite(args.posture_margin) or not 0 <= args.posture_margin <= 2:
        parser.error("--posture-margin must be in [0, 2]")
    if args.threads <= 0:
        parser.error("--threads must be positive")

    return args


def ensure_models(pose: bool, download_all: bool = False) -> None:
    """Download and prepare only missing model weights."""

    required_models = (False, True) if download_all else (pose,)

    for use_pose in required_models:
        name = "yolo26n-pose.pt" if use_pose else "yolo26n.pt"
        model_path = MODEL_DIR / name

        if model_path.is_file():
            print(f"Using existing model: {model_path}", flush=True)
            continue

        print(f"Downloading model: {name}", flush=True)
        load_model(pose=use_pose, download=True)

    if MODEL_PATH.is_file():
        print(f"Using existing model: {MODEL_PATH}", flush=True)
        return

    print("Preparing MobileCLIP posture model...", flush=True)

    subprocess.run(
        [
            sys.executable,
            str(Path(__file__).with_name("prepare_posture.py")),
            "--viewpoint",
            "drone",
        ],
        check=True,
    )

    print("All required models are ready.", flush=True)


def create_subscriber(context: zmq.Context, address: str) -> zmq.Socket:
    subscriber = context.socket(zmq.SUB)

    subscriber.setsockopt(zmq.SUBSCRIBE, TOPIC)
    subscriber.setsockopt(zmq.RCVHWM, 2)
    subscriber.setsockopt(zmq.RCVTIMEO, 500)
    subscriber.setsockopt(zmq.LINGER, 0)

    subscriber.connect(address)

    return subscriber


def to_bgr_image(frame: FrameMessage) -> np.ndarray:
    """Convert received RGB888 bytes to OpenCV's BGR format."""
    rgb = frame.rgb
    expected_size = rgb.width * rgb.height * 3

    if len(rgb.data) != expected_size:
        raise ValueError(
            f"Invalid RGB frame size: expected {expected_size}, "
            f"received {len(rgb.data)}"
        )

    image = np.frombuffer(
        rgb.data,
        dtype=np.uint8,
    ).reshape(rgb.height, rgb.width, 3)

    return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)


def main() -> None:
    args = parse_args()

    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)

    ensure_models(
        pose=args.pose,
        download_all=args.download_models,
    )

    if args.download_models:
        return

    image_posture = ImagePostureClassifier(
        min_margin=args.posture_margin
    )

    detector = PersonDetector(
        args.confidence,
        pose=args.pose,
        track=args.track,
    )

    records = RecordBuffer(
        args.output_dir,
        args.keep_records,
    )

    result_sender = ResultSender(
        records=records,
        address=(
            f"tcp://{os.getenv('RESULT_RECEIVER_HOST', 'host.docker.internal')}:"
            f"{os.getenv('RESULT_RECEIVER_PORT', '5005')}"
        ),
    )

    stop_requested = Event()

    signal.signal(
        signal.SIGTERM,
        lambda *_: stop_requested.set(),
    )
    signal.signal(
        signal.SIGINT,
        lambda *_: stop_requested.set(),
    )

    context = zmq.Context()
    subscriber = create_subscriber(context, args.address)

    print(f"Connected to ZeroMQ publisher: {args.address}", flush=True)
    print(f"Saving detection records to: {records.path}", flush=True)

    previous_detection_at = None

    try:
        result_sender.start()

        while not stop_requested.is_set():
            try:
                parts = subscriber.recv_multipart()
            except zmq.Again:
                continue

            received_at_ns = time_ns()

            try:
                frame = decode_message(parts)
            except (ValueError, KeyError, TypeError) as error:
                print(f"Invalid AI frame: {error}", flush=True)
                continue

            try:
                image = to_bgr_image(frame)
            except ValueError as error:
                print(f"Invalid RGB data: {error}", flush=True)
                continue

            # Detect people in the received RGB image.
            result = detector.detect(image)

            # Create the detection record.
            record = create_record(
                result,
                frame.rgb.frame_id,
                received_at_ns,
            )

            # Classify the posture of each detected person.
            image_posture.apply(image, record)

            record["record_id"] = uuid4().hex

            # Save the results in the local ring buffer.
            records.append(record)

            completed_at = perf_counter()

            fps = (
                0.0
                if previous_detection_at is None
                else 1.0 / max(
                    completed_at - previous_detection_at,
                    1e-9,
                )
            )

            previous_detection_at = completed_at

            thermal_status = (
                "available" if frame.thermal is not None else "missing"
            )

            print(
                f"Frame #{frame.rgb.frame_id} | "
                f"Persons: {record['person_count']} | "
                f"FPS: {fps:.1f} | "
                f"Thermal: {thermal_status}",
                flush=True,
            )

    finally:
        result_sender.close()
        subscriber.close(linger=0)
        context.term()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Stopped.")
    except (
        OSError,
        RuntimeError,
        cv2.error,
        zmq.ZMQError,
        subprocess.CalledProcessError,
    ) as error:
        raise SystemExit(str(error)) from error
