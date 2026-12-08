"""Run ONNX person tracking, posture and fire/smoke detection on ZeroMQ frames."""

import argparse
import os
import signal
from math import isfinite
from pathlib import Path
from threading import Event
from time import perf_counter, time_ns
from uuid import uuid4

import cv2
import numpy as np
import zmq

from detector import Detector, create_record
from frame_wire import TOPIC, FrameMessage, decode_message
from heat_sources import add_heat_source_arguments, detect_heat_sources, heat_source_config
from image_posture import ImagePostureClassifier
from record_buffer import RecordBuffer
from result_sender import ResultSender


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
    parser.add_argument("--person-confidence", "--confidence", type=float, default=0.5,
                        help="Minimum person confidence (0, 1], default: 0.5")
    parser.add_argument("--fire-confidence", type=float, default=0.5,
                        help="Minimum fire/smoke confidence (0, 1], default: 0.5")
    parser.add_argument("--keep-records", type=int, default=600)
    parser.add_argument("--no-posture", action="store_true",
                        help="Skip MobileCLIP posture classification; posture.onnx is not needed")
    parser.add_argument("--posture-margin", type=float, default=0.01)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "data" / "imr_records",
    )

    add_heat_source_arguments(parser)
    args = parser.parse_args()

    if not 0 < args.person_confidence <= 1:
        parser.error("--person-confidence must be greater than 0 and at most 1")
    if not 0 < args.fire_confidence <= 1:
        parser.error("--fire-confidence must be greater than 0 and at most 1")
    if args.keep_records <= 0:
        parser.error("--keep-records must be positive")
    if not isfinite(args.posture_margin) or not 0 <= args.posture_margin <= 2:
        parser.error("--posture-margin must be in [0, 2]")
    try:
        args.heat_config = heat_source_config(args)
    except ValueError as error:
        parser.error(str(error))

    return args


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

    cv2.setNumThreads(1)

    image_posture = (
        None if args.no_posture
        else ImagePostureClassifier(min_margin=args.posture_margin)
    )

    detector = Detector(
        person_confidence=args.person_confidence,
        fire_confidence=args.fire_confidence,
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

            # Use the same ONNX detection and record schema as the webcam demo.
            result = detector.detect(image)

            # Create the detection record.
            record = create_record(
                result,
                frame.rgb.frame_id,
                received_at_ns,
            )

            thermal = frame.thermal
            thermal_status = "missing"
            if thermal is not None:
                temperatures = np.asarray(thermal.temperatures_c, dtype=np.float32).reshape(
                    thermal.height, thermal.width,
                )
                analysis = detect_heat_sources(temperatures, args.heat_config)
                record["thermal"] = {
                    "frame_id": thermal.frame_id,
                    "timestamp_ns": thermal.timestamp_ns,
                    "width": thermal.width,
                    "height": thermal.height,
                    "time_difference_ns": frame.time_difference_ns,
                    **analysis,
                }
                if analysis["frame_stats"] is not None:
                    sources = analysis["heat_sources"]
                    record["ir_hotspot"] = bool(sources)
                    thermal_status = f"{len(sources)} heat source(s)"
                else:
                    thermal_status = "no valid readings"

            # Classify the posture of each detected person.
            if image_posture is not None:
                image_posture.apply(image, record)
            else:
                for person in record["persons"]:
                    person["posture_classification"] = None
                record["posture_inference_ms"] = None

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
        ValueError,
        cv2.error,
        zmq.ZMQError,
    ) as error:
        raise SystemExit(str(error)) from error
