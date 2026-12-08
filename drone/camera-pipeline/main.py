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

    video_width = int(os.getenv("VIDEO_WIDTH", "1280"))
    video_height = int(os.getenv("VIDEO_HEIGHT", "720"))
    video_frame_rate = int(os.getenv("VIDEO_FPS", "30"))
    video_bitrate_kbps = int(os.getenv("VIDEO_BITRATE_KBPS", "5000"))
    if min(video_width, video_height, video_frame_rate, video_bitrate_kbps) <= 0:
        raise ValueError("Video dimensions, FPS and bitrate must be positive")
    if video_width % 32 or video_height % 2:
        raise ValueError("Video width must be a multiple of 32 and height must be even")
    if video_frame_rate < 2:
        raise ValueError("VIDEO_FPS must be at least 2 for the AI branch")
    rgb_camera = RgbCamera(
        width=video_width, height=video_height, frame_rate=video_frame_rate,
    )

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
        rgb_frame_rate=video_frame_rate,
        thermal_frame_rate=thermal_rate,
        ai_frame_rate=2,
        video_bitrate_kbps=video_bitrate_kbps,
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
    print(
        f"Video: {video_width}x{video_height} at {video_frame_rate} FPS, "
        f"H.264 {video_bitrate_kbps} kbit/s; AI: 640x360 at up to 2 FPS",
        flush=True,
    )
    pipeline.run(number_of_frames=requested_frames or None)


if __name__ == "__main__":
    main()
