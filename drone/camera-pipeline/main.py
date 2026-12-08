import os

from math import isfinite
from pathlib import Path

from cameras import RgbCamera
from fake_cameras import FakeThermalCamera
from pipeline import Pipeline
from frame_publisher import FramePublisher
from stream_destination import StreamDestination
from rolling_recording import RollingRecording


def main() -> None:
    thermal_rate = float(os.getenv("THERMAL_MOCK_FPS", "8"))
    if not isfinite(thermal_rate) or thermal_rate <= 0:
        raise ValueError("THERMAL_MOCK_FPS must be finite and positive")
    frames_path = os.getenv("THERMAL_MOCK_FRAMES")
    default_frames = Path("/thermal/frames.csv")
    thermal_camera = FakeThermalCamera(
        Path(frames_path) if frames_path else default_frames if default_frames.is_file() else None,
    )
    rgb_camera = RgbCamera(width=640, height=360)

    receiver_host = os.getenv("VIDEO_RECEIVER_HOST", "").strip()
    destination = (
        StreamDestination(
            host=receiver_host,
            port=int(os.getenv("VIDEO_RECEIVER_PORT", "5004")),
        )
        if receiver_host
        else None
    )

    publish_address = os.getenv("AI_PUBLISH_ADDRESS", "tcp://0.0.0.0:5555").strip()
    frame_publisher = FramePublisher(publish_address) if publish_address else None

    pipeline = Pipeline(
        rgb_camera=rgb_camera,
        thermal_camera=thermal_camera,
        rgb_frame_rate=10,
        thermal_frame_rate=thermal_rate,
        ai_frame_rate=2,
        stream_destination=destination,
        frame_publisher=frame_publisher,
        recording=RollingRecording(
            directory=Path("/recordings"),
            name="rgb",
            segment_seconds=int(os.getenv("RECORD_SEGMENT_SECONDS", "10")),
            keep_seconds=int(os.getenv("RECORD_KEEP_SECONDS", "600")),
        ),
    )

    requested_frames = int(os.getenv("DRONE_FRAME_COUNT", "0"))
    pipeline.run(number_of_frames=requested_frames or None)


if __name__ == "__main__":
    main()
